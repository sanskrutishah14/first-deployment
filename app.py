import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_test = x_test / 255.0 

model = tf.keras.models.load_model("mnist_model.h5")

st.title("MNIST Digit Recognizer")

index = st.slider("Pick an index", 0, len(x_test)-1, 0)

fig, ax = plt.subplots()
ax.imshow(x_test[index], cmap="gray")
ax.axis("off")
st.pyplot(fig)

img = np.expand_dims(x_test[index], axis=0)  
prediction = np.argmax(model.predict(img))

st.write(f"Actual Label: {y_test[index]}")
st.write(f"Predicted Label: {prediction}")
