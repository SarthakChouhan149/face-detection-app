import cv2
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import threading
import numpy as np

class FaceDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Detection App")
        self.root.geometry("800x600")
        
        # Initialize variables
        self.cap = None
        self.is_webcam_running = False
        self.current_frame = None
        
        # Load Haar cascade for face detection
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        except Exception as e:
            messagebox.showerror("Error", f"Could not load face cascade classifier: {e}")
            return
        
        self.setup_ui()
    
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Face Detection App", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 10))
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Webcam controls
        webcam_frame = ttk.LabelFrame(control_frame, text="Webcam", padding="10")
        webcam_frame.pack(fill="x", pady=(0, 10))
        
        self.webcam_button = ttk.Button(webcam_frame, text="Start Webcam", 
                                       command=self.toggle_webcam)
        self.webcam_button.pack(fill="x", pady=2)
        
        self.capture_button = ttk.Button(webcam_frame, text="Capture Photo", 
                                        command=self.capture_photo, state="disabled")
        self.capture_button.pack(fill="x", pady=2)
        
        # File controls
        file_frame = ttk.LabelFrame(control_frame, text="File Operations", padding="10")
        file_frame.pack(fill="x", pady=(0, 10))
        
        ttk.Button(file_frame, text="Load Image", 
                  command=self.load_image).pack(fill="x", pady=2)
        
        ttk.Button(file_frame, text="Save Current", 
                  command=self.save_image).pack(fill="x", pady=2)
        
        # Detection settings
        settings_frame = ttk.LabelFrame(control_frame, text="Detection Settings", padding="10")
        settings_frame.pack(fill="x", pady=(0, 10))
        
        # Scale factor
        ttk.Label(settings_frame, text="Scale Factor:").pack(anchor="w")
        self.scale_var = tk.DoubleVar(value=1.1)
        scale_scale = ttk.Scale(settings_frame, from_=1.05, to=1.5, 
                               variable=self.scale_var, orient="horizontal")
        scale_scale.pack(fill="x", pady=2)
        
        # Min neighbors
        ttk.Label(settings_frame, text="Min Neighbors:").pack(anchor="w")
        self.neighbors_var = tk.IntVar(value=5)
        neighbors_scale = ttk.Scale(settings_frame, from_=3, to=10, 
                                   variable=self.neighbors_var, orient="horizontal")
        neighbors_scale.pack(fill="x", pady=2)
        
        # Statistics
        stats_frame = ttk.LabelFrame(control_frame, text="Statistics", padding="10")
        stats_frame.pack(fill="x")
        
        self.faces_count_label = ttk.Label(stats_frame, text="Faces detected: 0")
        self.faces_count_label.pack(anchor="w")
        
        self.fps_label = ttk.Label(stats_frame, text="FPS: 0")
        self.fps_label.pack(anchor="w")
        
        # Display area
        display_frame = ttk.LabelFrame(main_frame, text="Display", padding="10")
        display_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        display_frame.columnconfigure(0, weight=1)
        display_frame.rowconfigure(0, weight=1)
        
        self.image_label = ttk.Label(display_frame, text="No image loaded", 
                                    background="gray90", anchor="center")
        self.image_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Status bar
        self.status_label = ttk.Label(main_frame, text="Ready", relief="sunken")
        self.status_label.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
    
    def toggle_webcam(self):
        if not self.is_webcam_running:
            self.start_webcam()
        else:
            self.stop_webcam()
    
    def start_webcam(self):
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                raise Exception("Could not open webcam")
            
            self.is_webcam_running = True
            self.webcam_button.config(text="Stop Webcam")
            self.capture_button.config(state="normal")
            self.status_label.config(text="Webcam started")
            
            # Start webcam thread
            self.webcam_thread = threading.Thread(target=self.webcam_loop, daemon=True)
            self.webcam_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start webcam: {e}")
    
    def stop_webcam(self):
        self.is_webcam_running = False
        if self.cap:
            self.cap.release()
        
        self.webcam_button.config(text="Start Webcam")
        self.capture_button.config(state="disabled")
        self.status_label.config(text="Webcam stopped")
    
    def webcam_loop(self):
        import time
        fps_counter = 0
        fps_start_time = time.time()
        
        while self.is_webcam_running:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect faces and update display
            processed_frame, face_count = self.detect_faces(frame)
            self.current_frame = processed_frame.copy()
            
            # Update display
            self.update_display(processed_frame)
            
            # Update statistics
            self.faces_count_label.config(text=f"Faces detected: {face_count}")
            
            # Calculate FPS
            fps_counter += 1
            if fps_counter >= 30:  # Update FPS every 30 frames
                fps = 30 / (time.time() - fps_start_time)
                self.fps_label.config(text=f"FPS: {fps:.1f}")
                fps_counter = 0
                fps_start_time = time.time()
            
            time.sleep(0.01)  # Small delay to prevent excessive CPU usage
    
    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_var.get(),
            minNeighbors=int(self.neighbors_var.get()),
            minSize=(30, 30)
        )
        
        # Draw rectangles around faces
        result_frame = frame.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(result_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(result_frame, 'Face', (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        return result_frame, len(faces)
    
    def update_display(self, frame):
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image and then to PhotoImage
        pil_image = Image.fromarray(rgb_frame)
        
        # Resize to fit display area
        display_size = (480, 360)
        pil_image.thumbnail(display_size, Image.Resampling.LANCZOS)
        
        photo = ImageTk.PhotoImage(pil_image)
        
        # Update label
        self.image_label.config(image=photo, text="")
        self.image_label.image = photo  # Keep a reference
    
    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            try:
                # Load image
                image = cv2.imread(file_path)
                if image is None:
                    raise Exception("Could not load image")
                
                # Detect faces
                processed_image, face_count = self.detect_faces(image)
                self.current_frame = processed_image.copy()
                
                # Update display
                self.update_display(processed_image)
                
                # Update statistics
                self.faces_count_label.config(text=f"Faces detected: {face_count}")
                self.status_label.config(text=f"Loaded: {file_path}")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {e}")
    
    def capture_photo(self):
        if self.current_frame is not None:
            filename = filedialog.asksaveasfilename(
                defaultextension=".jpg",
                filetypes=[
                    ("JPEG files", "*.jpg"),
                    ("PNG files", "*.png"),
                    ("All files", "*.*")
                ]
            )
            
            if filename:
                try:
                    cv2.imwrite(filename, self.current_frame)
                    self.status_label.config(text=f"Saved: {filename}")
                    messagebox.showinfo("Success", f"Photo saved as {filename}")
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to save photo: {e}")
    
    def save_image(self):
        if self.current_frame is not None:
            filename = filedialog.asksaveasfilename(
                defaultextension=".jpg",
                filetypes=[
                    ("JPEG files", "*.jpg"),
                    ("PNG files", "*.png"),
                    ("All files", "*.*")
                ]
            )
            
            if filename:
                try:
                    cv2.imwrite(filename, self.current_frame)
                    self.status_label.config(text=f"Saved: {filename}")
                    messagebox.showinfo("Success", f"Image saved as {filename}")
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to save image: {e}")
        else:
            messagebox.showwarning("Warning", "No image to save")
    
    def on_closing(self):
        self.stop_webcam()
        self.root.destroy()

def main():
    # Check if OpenCV is available
    try:
        import cv2
    except ImportError:
        print("Error: OpenCV is not installed. Please install it using:")
        print("pip install opencv-python")
        return
    
    # Check if PIL is available
    try:
        from PIL import Image, ImageTk
    except ImportError:
        print("Error: Pillow is not installed. Please install it using:")
        print("pip install Pillow")
        return
    
    root = tk.Tk()
    app = FaceDetectionApp(root)
    
    # Handle window closing
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    root.mainloop()

if __name__ == "__main__":
    main()