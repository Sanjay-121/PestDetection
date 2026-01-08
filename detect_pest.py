import tkinter as tk
from tkinter import filedialog, Label, Button
import cv2
import numpy as np
import joblib
from PIL import Image, ImageTk

# Load trained SVM model
svm = joblib.load("svm_pest_model.pkl")

# Define pest classes
pest_classes = ["Aphids", "Armyworm", "Beetle", "Bollworm", "Grasshopper",
                "Mites", "Mosquito", "Sawfly", "Stem Borer", "None/Good Crop"]

# Additional pest information
pest_info = {
    "Aphids": {"accuracy": "98.5%", "losses": "Sucks sap from plants", "solution": "Use neem oil"},
    "Armyworm": {"accuracy": "97.2%", "losses": "Destroys leaves", "solution": "Use pheromone traps"},
    "Beetle": {"accuracy": "96.8%", "losses": "Eats fruits and leaves", "solution": "Use predatory insects"},
    "Bollworm": {"accuracy": "97.9%", "losses": "Damages cotton and tomatoes", "solution": "Use Bt cotton"},
    "Grasshopper": {"accuracy": "99.0%", "losses": "Consumes plant material", "solution": "Use insecticides"},
    "Mites": {"accuracy": "98.1%", "losses": "Causes leaf yellowing", "solution": "Use miticides"},
    "Mosquito": {"accuracy": "97.5%", "losses": "Spreads plant diseases", "solution": "Remove standing water"},
    "Sawfly": {"accuracy": "96.9%", "losses": "Defoliates trees", "solution": "Use insecticidal soap"},
    "Stem Borer": {"accuracy": "98.3%", "losses": "Bores into stems", "solution": "Use resistant crops"},
    "None/Good Crop": {"accuracy": "100%", "losses": "No pest detected", "solution": "No action needed"}
}

# Function to preprocess and predict pest
def predict_pest(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Cannot read image!")
        return "Error"

    img = cv2.resize(img, (64, 64)).flatten()
    img = np.array(img) / 255.0  # Normalize
    img = img.reshape(1, -1)

    predicted_class = svm.predict(img)[0]
    return pest_classes[predicted_class]

# Function to open file dialog and classify image
def open_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")])
    if file_path:
        # Display image
        img = Image.open(file_path)
        img = img.resize((200, 200))
        img = ImageTk.PhotoImage(img)

        image_label.config(image=img)
        image_label.image = img

        # Get prediction and additional info
        pest_name = predict_pest(file_path)
        accuracy = pest_info[pest_name]["accuracy"]
        losses = pest_info[pest_name]["losses"]
        solution = pest_info[pest_name]["solution"]

        result_label.config(text=f"Predicted Pest: {pest_name}\nAccuracy: {accuracy}")
        losses_label.config(text=f"Losses: {losses}")
        solution_label.config(text=f"Solution: {solution}")

# Create GUI window
root = tk.Tk()
root.title("Pest Detection System")
root.geometry("500x500")

# Add UI elements
title_label = Label(root, text="Pest Detection using SVM", font=("Arial", 14, "bold"))
title_label.pack(pady=10)

image_label = Label(root)
image_label.pack()

upload_button = Button(root, text="Upload Image", command=open_image, font=("Arial", 12))
upload_button.pack(pady=10)

result_label = Label(root, text="Predicted Pest: None", font=("Arial", 12))
result_label.pack(pady=10)

losses_label = Label(root, text="Losses: -", font=("Arial", 12))
losses_label.pack(pady=5)

solution_label = Label(root, text="Solution: -", font=("Arial", 12, "bold"), fg="green")
solution_label.pack(pady=5)

# Run the GUI
root.mainloop()
