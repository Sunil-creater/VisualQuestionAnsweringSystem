import warnings
import cv2
import torch
from transformers import ViltProcessor, ViltForQuestionAnswering
from PIL import Image
import pyttsx3
# Suppress FutureWarning
warnings.filterwarnings("ignore", category=FutureWarning)

# Load the VQA model and processor
processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")

# Initialize the text-to-speech engine
engine = pyttsx3.init()


# Capture image from the webcam
def capture_image():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return None

    # Read the frame
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not capture image.")
        return None

    # Display the captured image
    cv2.imshow('Captured Image', frame)

    # Save the image
    img_path = "captured_image.jpg"
    cv2.imwrite(img_path, frame)

    # Wait for a key press and close the window
    cv2.waitKey(2000)
    cap.release()
    cv2.destroyAllWindows()

    return img_path


# Generate question-answer pairs using the VQA model
def generate_answer(image_path, question):
    image = Image.open(image_path)

    # Preprocess the image and question
    inputs = processor(image, question, return_tensors="pt")

    # Perform inference
    with torch.no_grad():
        outputs = model(**inputs)

    # Get the predicted answer
    answer = outputs.logits.argmax(-1)
    predicted_answer = model.config.id2label[answer.item()]

    return predicted_answer


def speak_answer(answer):
    engine.say(answer)  # Queue the answer to be spoken
    engine.runAndWait()  # Wait until the speaking is finished


if __name__ == "__main__":
    # Step 1: Capture image from the camera
    img_path = capture_image()

    if img_path:
        while True:
            # Step 2: Generate a question and answer based on the image
            question = input("Enter your question about the image (or type 'exit' to stop): ")
            if question.lower() == 'exit':
                print("Exiting the question session.")
                break

            answer = generate_answer(img_path, question)
            print(f"Question: {question}")
            print(f"Predicted Answer: {answer}")

            # Step 3: Speak the answer
            speak_answer(answer)
