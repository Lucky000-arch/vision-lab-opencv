import cv2, numpy as np, tkinter as tk                     # L1:  OpenCV, NumPy, Tkinter GUI toolkit
from tkinter import filedialog, messagebox                  # L2:  OS file dialogs + popup warnings
from PIL import Image, ImageTk                              # L3:  Pillow bridges cv2 arrays to Tkinter

BG,PANEL,ACC,TXT,SAV = "#0d0d0d","#1a1a1a","#00ff99","#c0c0c0","#1a6b4a"  # L5: Dark theme colours

OPS = ["Gaussian Blur","Median Blur","Bilateral","Sobel","Canny","Contrast",  # L7: All operation names
       "CLAHE","Cartoon Effect","Pencil Sketch","Vignette","Face Detect"]     # L8: index 0-10

HAAR = cv2.data.haarcascades                               # L10: Path to built-in Haar cascade XMLs

def process(img, op, k, sig, t1, t2, alpha, beta, clip):   # L12: Single dispatcher — all 11 ops
    k = k | 1                                               # L13: Bitwise OR — always forces odd kernel
    if op==0: return cv2.GaussianBlur(img,(k,k),sig)        # L14: Weighted neighbourhood average
    if op==1: return cv2.medianBlur(img,k)                  # L15: Sort neighbours, pick median
    if op==2: return cv2.bilateralFilter(img,k,sig,sig)     # L16: Smooth + edge-preserving filter
    if op==3:                                               # L17: Sobel Edge Detection
        g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)              # L18: Grayscale for gradient computation
        if sig>0: g=cv2.GaussianBlur(g,(k,k),sig)          # L19: Optional pre-blur via Sigma slider
        sk=max(1,min(k,7))                                  # L20: Sobel ksize must be 1,3,5, or 7
        mx=cv2.magnitude(cv2.Sobel(g,cv2.CV_64F,1,0,ksize=sk), # L21: Gradient X — vertical edges
                         cv2.Sobel(g,cv2.CV_64F,0,1,ksize=sk)) # L22: Gradient Y — horizontal edges
        return cv2.cvtColor(np.uint8(np.clip(mx,0,255)),cv2.COLOR_GRAY2BGR) # L23: Clip, back to BGR
    if op==4:                                               # L22: Canny Edge Detection
        return cv2.cvtColor(cv2.Canny(cv2.cvtColor(img,    # L23: Grayscale → 4-stage Canny pipeline
            cv2.COLOR_BGR2GRAY),t1,t2),cv2.COLOR_GRAY2BGR) # L24: Dual threshold, result back to BGR
    if op==5: return cv2.convertScaleAbs(img,alpha=alpha/10,beta=beta) # L25: alpha*pixel + beta
    if op==6:                                               # L26: CLAHE contrast enhancement
        l,a,b=cv2.split(cv2.cvtColor(img,cv2.COLOR_BGR2LAB))   # L27: LAB split — L=lightness only
        return cv2.cvtColor(cv2.merge((cv2.createCLAHE(         # L28: CLAHE on L channel only
            clip/10,(8,8)).apply(l),a,b)),cv2.COLOR_LAB2BGR)    # L29: Merge, convert back to BGR
    if op==7:                                               # L30: Cartoon Effect
        sm=cv2.bilateralFilter(img,9,max(sig,75),max(sig,75))   # L31: Flatten colours, keep edges
        blk=cv2.medianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),k) # L32: Blur grayscale for lines
        edg=cv2.adaptiveThreshold(blk,255,cv2.ADAPTIVE_THRESH_MEAN_C, # L33: Local mean thresholding
                                  cv2.THRESH_BINARY,k,5)        # L34: Creates bold cartoon outlines
        return cv2.bitwise_and(sm,cv2.cvtColor(edg,cv2.COLOR_GRAY2BGR)) # L35: Overlay lines on colour
    if op==8:                                               # L36: Pencil Sketch
        ss=max(1,sig) if sig>0 else 60                      # L37: sigma_s controls stroke smoothness
        gray,_=cv2.pencilSketch(img,sigma_s=ss,sigma_r=0.07,   # L38: Built-in sketch algorithm
                                shade_factor=max(0.01,alpha/200)) # L39: shade_factor = pencil darkness
        return cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)        # L40: Grayscale sketch → BGR for display
    if op==9:                                               # L41: Vignette Effect
        r,c=img.shape[:2]                                   # L42: Get image height and width
        sp=max(50.0,c*(sig/150)) if sig>0 else c*0.55       # L43: Spread controls bright-centre size
        mask=(lambda gx,gy:gy@gx.T)(cv2.getGaussianKernel(c,sp),  # L44: 2D mask via outer product
                                     cv2.getGaussianKernel(r,sp*r/c)) # L45: Width × Height Gaussians
        mask=mask/mask.max(); out=img.astype(float)         # L46: Normalise mask, float image copy
        for i in range(3): out[:,:,i]*=mask                 # L47: Multiply each channel by mask
        return np.uint8(np.clip(out,0,255))                 # L48: Clip 0-255, return result
    # ── op==10: FACE & EYE DETECTION (Haar Cascade) ──────── # L49: Standout feature
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)               # L50: Cascade needs grayscale input
    eq=cv2.equalizeHist(gray)                               # L51: Equalise histogram — improves detection
    fc=cv2.CascadeClassifier(HAAR+'haarcascade_frontalface_default.xml') # L52: Load face classifier
    ec=cv2.CascadeClassifier(HAAR+'haarcascade_eye.xml')    # L53: Load eye classifier
    scale=1.0+max(int(sig),5)/100                           # L54: scaleFactor >1.0; sig=10 → 1.10
    minn=max(1,k//5)                                        # L55: minNeighbors; k=15 → 3 (default safe)
    faces=fc.detectMultiScale(eq,scaleFactor=scale,         # L56: Slide window across image pyramid
                              minNeighbors=minn,minSize=(40,40)) # L57: Reject tiny false positives
    out=img.copy()                                          # L58: Work on a copy, preserve original
    nf=0 if not isinstance(faces,np.ndarray) else len(faces) # L59: Count detected faces safely
    for (x,y,w,h) in (faces if nf>0 else []):              # L60: Loop over each detected face box
        cv2.rectangle(out,(x,y),(x+w,y+h),(0,255,0),3)     # L61: Green rectangle around face
        cv2.putText(out,"Face",(x,max(y-10,10)),            # L62: Label above each bounding box
                    cv2.FONT_HERSHEY_SIMPLEX,0.75,(0,255,0),2)  # L63: Green label text
        roi_g=eq[y:y+h,x:x+w]; roi_c=out[y:y+h,x:x+w]    # L64: Crop face region for eye search
        eyes=ec.detectMultiScale(roi_g,1.1,3,minSize=(15,15)) # L65: Detect eyes inside face region
        for (ex,ey,ew,eh) in (eyes if isinstance(eyes,np.ndarray) else []): # L66: Eye boxes loop
            cv2.rectangle(roi_c,(ex,ey),(ex+ew,ey+eh),(255,180,0),2) # L67: Orange box per eye
    label=f"{nf} face(s) detected" if nf>0 else "No faces found — try a portrait image" # L68: Message
    cv2.putText(out,label,(10,35),cv2.FONT_HERSHEY_SIMPLEX,0.85,(0,255,0),2) # L69: Print on image
    return out                                              # L70: Return annotated result

class App:                                                  # L72: Main GUI application class
    def __init__(self,root):                                # L73: Constructor — builds all widgets
        root.title("VISION LAB"); root.configure(bg=BG); root.geometry("1150x720") # L74: Window
        self.root=root; self.img=None; self.res=None        # L75: Loaded image + processed result
        tk.Frame(root,bg=ACC,height=3).pack(fill=tk.X)     # L76: 3px green accent top-border
        tk.Label(root,text="  VISION LAB  -  Image Filtering, Enhancement & Detection", # L77: Title
                 bg=BG,fg=ACC,font=("Courier",14,"bold")).pack(pady=4)                   # L78: Style

        top=tk.Frame(root,bg=BG); top.pack(fill=tk.X,padx=12,pady=2)        # L80: Button toolbar
        tk.Button(top,text="LOAD IMAGE",command=self.load,bg=ACC,fg=BG,      # L81: Load button
                  font=("Courier",10,"bold"),relief=tk.FLAT,padx=8,          # L82: Flat green style
                  cursor="hand2").pack(side=tk.LEFT,padx=(0,6))              # L83: Left of toolbar
        tk.Button(top,text="SAVE RESULT",command=self.save,bg=SAV,fg="white",# L84: Save button
                  font=("Courier",10,"bold"),relief=tk.FLAT,padx=8,          # L85: Dark green style
                  cursor="hand2").pack(side=tk.LEFT,padx=(0,12))             # L86: Next to Load

        self.op=tk.IntVar()                                 # L88: Tracks selected operation 0-10
        rb=tk.Frame(root,bg=BG); rb.pack(fill=tk.X,padx=12,pady=(0,2))      # L89: Radio button area
        for i,o in enumerate(OPS):                         # L90: Build all 11 pill radio buttons
            tk.Radiobutton(rb,text=o,variable=self.op,     # L91: All in one row
                value=i,command=self.update,bg=BG,fg=TXT,selectcolor=PANEL, # L92: Selected = dark panel
                font=("Courier",8),indicatoron=0,relief=tk.FLAT,            # L93: Pill style, no dot
                padx=5,pady=3,cursor="hand2").pack(side=tk.LEFT,padx=1)     # L94: Pack left in row

        sf=tk.Frame(root,bg=PANEL,pady=4); sf.pack(fill=tk.X,padx=12,pady=2) # L98: Sliders panel
        self.sv={}                                          # L99: Dict stores all 7 slider references
        for lbl,lo,hi,df in [("Kernel",3,51,15),("Sigma",0,150,60),         # L100: Slider params
            ("Thresh-1",0,500,100),("Thresh-2",0,500,200),                   # L101: (name,min,max,def)
            ("Alpha x10",1,50,10),("Beta",-150,150,0),("Clip x10",5,100,20)]: # L102: 7 sliders total
            c=tk.Frame(sf,bg=PANEL); c.pack(side=tk.LEFT,expand=True,padx=3) # L103: Column per slider
            tk.Label(c,text=lbl,bg=PANEL,fg=ACC,font=("Courier",8,"bold")).pack() # L104: Label above
            s=tk.Scale(c,from_=lo,to=hi,orient=tk.HORIZONTAL,bg=PANEL,fg=TXT,    # L105: Slider widget
                       highlightthickness=0,troughcolor="#2a2a2a",            # L106: Dark trough track
                       activebackground=ACC,length=118,font=("Courier",8),    # L107: Green when dragged
                       command=lambda _:self.update()); s.set(df); s.pack()   # L108: Live update
            self.sv[lbl]=s                                  # L109: Store by label name

        dp=tk.Frame(root,bg=BG); dp.pack(fill=tk.BOTH,expand=True,padx=12,pady=4) # L111: Image area
        for attr,title in[("lo","  ORIGINAL"),("lr","  RESULT")]:           # L112: Two panel loop
            pf=tk.Frame(dp,bg=PANEL); pf.pack(side=tk.LEFT,expand=True,fill=tk.BOTH,padx=4); pf.pack_propagate(False) # L113
            tk.Label(pf,text=title,bg=PANEL,fg=ACC,font=("Courier",10,"bold")).pack(pady=3)  # L114
            lb=tk.Label(pf,bg=PANEL,text="no image loaded",fg="#555",font=("Courier",9))    # L115
            lb.pack(expand=True,fill=tk.BOTH,padx=3,pady=3); setattr(self,attr,lb) # L116: Attach

        self.status=tk.Label(root,text="  Load a .jpg / .jpeg / .png image to begin", # L118: Status
                             bg=PANEL,fg=ACC,font=("Courier",9),anchor=tk.W,padx=10,pady=3) # L119
        self.status.pack(fill=tk.X,padx=12,pady=(0,6))     # L120: Full-width bottom strip

    def load(self):                                         # L122: Load image from disk
        p=filedialog.askopenfilename(filetypes=[("Images","*.jpg *.jpeg *.png")]) # L123: Filter types
        if p: self.img=cv2.imread(p); self.update()        # L124: Read image array, refresh GUI

    def save(self):                                         # L126: Save result to disk
        if self.res is None:                                # L127: Guard: nothing processed yet
            messagebox.showwarning("No Result","Process an image first."); return # L128: Popup
        default=f"{OPS[self.op.get()].replace(' ','_')}_result.png" # L129: Smart filename
        path=filedialog.asksaveasfilename(defaultextension=".png",initialfile=default, # L130: Dialog
            filetypes=[("PNG","*.png"),("JPEG","*.jpg"),("All Files","*.*")]) # L131: Formats
        if path: cv2.imwrite(path,self.res)                 # L132: Write BGR array to file
        if path: self.status.config(text=f"  Saved: {path}") # L133: Confirm in status bar

    def update(self):                                       # L135: Runs on every slider/op change
        if self.img is None: return                         # L136: Guard: no image loaded
        g=self.sv                                           # L137: Shorthand for slider dict
        k,sig=g["Kernel"].get(),g["Sigma"].get()            # L138: Kernel and sigma
        t1,t2=g["Thresh-1"].get(),g["Thresh-2"].get()       # L139: Canny thresholds
        alpha,beta,clip=g["Alpha x10"].get(),g["Beta"].get(),g["Clip x10"].get() # L140: Rest
        self.res=process(self.img,self.op.get(),k,sig,t1,t2,alpha,beta,clip)     # L141: Run op
        self._show(self.img,self.lo); self._show(self.res,self.lr) # L142: Render both panels
        extra = f"  scaleFactor={1+max(sig,5)/100:.2f}  minNeighbors={max(1,k//5)}" \
                if self.op.get()==10 else \
                f"  alpha={alpha/10:.1f}  beta={beta}  shade={alpha/200:.2f}  clip={clip/10:.1f}" # L145
        self.status.config(text=                            # L146: Smart status bar
            f"  {OPS[self.op.get()]}  |  k={k|1}  sigma={sig}  t1={t1}  t2={t2}{extra}") # L147

    def _show(self,img,lbl):                                # L149: Fit and render image in panel
        self.root.update_idletasks()                        # L150: Force tkinter geometry refresh
        rw=self.root.winfo_width(); rh=self.root.winfo_height()  # L151: Stable root window size
        W,H=max(rw//2-30,380),max(rh-280,260)              # L152: Half-width panel, minus UI chrome
        h,w=img.shape[:2]; sc=min(W/w,H/h,1.0)             # L153: Uniform scale, cap at 1.0
        nw,nh=max(int(w*sc),1),max(int(h*sc),1)            # L154: New scaled dimensions (min 1px)
        tk_img=ImageTk.PhotoImage(Image.fromarray(          # L155: Wrap array in PhotoImage
            cv2.cvtColor(cv2.resize(img,(nw,nh)),cv2.COLOR_BGR2RGB))) # L156: BGR->RGB + resize
        lbl.config(image=tk_img,text=""); lbl.image=tk_img  # L157: Display + hold ref vs GC

root=tk.Tk(); App(root); root.mainloop()                    # L158: Launch window and event loop

"""
Formulas for Image Processing Options:

1. Gaussian Blur:
   G(x, y) = (1 / (2 * pi * sigma^2)) * exp(-(x^2 + y^2) / (2 * sigma^2))

2. Median Blur:
   Output(x, y) = median { Input(x+i, y+j) | (i,j) in kernel_window }

3. Bilateral Filter:
   BF(p) = (1 / W) * sum_{q in S} [ G_s(||p - q||) * G_r(|I(p) - I(q)|) * I(q) ]
   where G_s is spatial Gaussian, G_r is range Gaussian.

4. Sobel Edge Detection:
   Gx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] * I
   Gy = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] * I
   Magnitude = sqrt(Gx^2 + Gy^2)

5. Canny Edge Detection:
   Uses Sobel derivatives, followed by non-maximum suppression, and hysteresis thresholding with t1 (minVal) and t2 (maxVal).

6. Contrast (Linear Scaling):
   Output(x, y) = alpha * Input(x, y) + beta

7. CLAHE (Contrast Limited Adaptive Histogram Equalization):
   Equalizes histogram on small grids (8x8) and clips histograms at a specific limit to avoid noise amplification.
   Transformation function: s_k = T(r_k) = sum_{j=0}^{k} p_r(r_j)

8. Cartoon Effect:
   Combines bilateral filter (for smooth colors) and edge mask (from adaptive thresholding on median-blurred grayscale image).
   Output = Bilateral_Filter(I) bitwise_and Adaptive_Threshold(Median_Blur(Gray(I)))

9. Pencil Sketch:
   Creates a sketch-like image using domain transform to preserve edges while smoothing flat regions.

10. Vignette:
    Mask(x, y) = Gaussian_1D_X(width) x Gaussian_1D_Y(height)
    Output(x, y) = Input(x, y) * Mask(x, y)

11. Face Detect (Haar Cascades):
    Uses Haar-like features which are difference of sum of pixels in adjacent rectangular regions:
    Feature_Value = Sum(Pixels in black area) - Sum(Pixels in white area)
"""
