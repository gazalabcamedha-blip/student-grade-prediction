import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Page title
st.title("Student Grade Prediction")
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
st.write("Predict a student's grade using Machine Learning.")

st.header("Student Performance Dashboard")

# Load student dataset
df = pd.read_csv("student_data.csv")

# Display total students
st.metric("Total Students", len(df))

# Display average marks
average_marks = df[["Math", "Physics", "Chemistry"]].mean().mean()
st.metric("Average Marks", round(average_marks, 2))

# Grade distribution
st.subheader("Grade Distribution")

grade_counts = df["Grade"].value_counts()





fig, ax = plt.subplots()
grade_counts.plot(kind="bar", ax=ax)
ax.set_xlabel("Grade")
ax.set_ylabel("Number of Students")
ax.set_title("Student Grade Distribution")

st.pyplot(fig)
plt.close(fig)

st.subheader("Dataset Preview")
st.dataframe(df.head(10))

st.subheader("Study Hours Distribution")

fig, ax = plt.subplots(figsize=(8, 4))
df["Study_Hours"].plot(kind="hist", bins=10, ax=ax)
ax.set_xlabel("Study Hours")
ax.set_ylabel("Number of Students")
ax.set_title("Distribution of Study Hours")

st.pyplot(fig)
plt.close(fig)

st.subheader("Subject-wise Average Marks")

subject_averages = df[["Math", "Physics", "Chemistry"]].mean()

fig, ax = plt.subplots(figsize=(8, 4))
subject_averages.plot(kind="bar", ax=ax)

ax.set_xlabel("Subjects")
ax.set_ylabel("Average Marks")
ax.set_title("Average Marks by Subject")
ax.set_ylim(0, 100)

st.pyplot(fig)
plt.close(fig)

# Load trained model
model = joblib.load("student_grade_model.pkl")

# Student details
study_hours = st.number_input("Study Hours", 0.0, 24.0, 5.0)
math = st.number_input("Math Marks", 0, 100, 70)
physics = st.number_input("Physics Marks", 0, 100, 70)
chemistry = st.number_input("Chemistry Marks", 0, 100, 70)

gender = st.selectbox("Gender", ["Female", "Male"])
part_time_job = st.selectbox("Part-Time Job", ["No", "Yes"])

# Prediction
if st.button("Predict Grade"):

    data = pd.DataFrame([{
        "Study_Hours": study_hours,
        "Math": math,
        "Physics": physics,
        "Chemistry": chemistry,
        "Gender_Female": 1 if gender == "Female" else 0,
        "Gender_Male": 1 if gender == "Male" else 0,
        "Part_Time_Job_No": 1 if part_time_job == "No" else 0,
        "Part_Time_Job_Yes": 1 if part_time_job == "Yes" else 0
    }])

    columns = joblib.load("model_columns.pkl")
    data = data.reindex(columns=columns, fill_value=0)

    prediction = model.predict(data)

    st.success(f"Predicted Grade: {prediction[0]}")

    st.session_state.prediction_history.append(prediction[0])

    st.subheader("Prediction History")

    for i, grade in enumerate(st.session_state.prediction_history, start=1):
        st.write(f"Prediction {i}: {grade}")


if st.button("Clear Prediction History"):
    st.session_state.prediction_history = []
    st.success("Prediction history cleared!")

    data = pd.DataFrame([{
        "Study_Hours": study_hours,
        "Math": math,
        "Physics": physics,
        "Chemistry": chemistry,
        "Gender_Female": 1 if gender == "Female" else 0,
        "Gender_Male": 1 if gender == "Male" else 0,
        "Part_Time_Job_No": 1 if part_time_job == "No" else 0,
        "Part_Time_Job_Yes": 1 if part_time_job == "Yes" else 0
    }])

    columns = joblib.load("model_columns.pkl")
    data = data.reindex(columns=columns, fill_value=0)

    prediction = model.predict(data)

    st.success(f"Predicted Grade: {prediction[0]}")

    st.subheader("About the Project")

st.write("""
This project uses Machine Learning to predict student grades
based on study hours, subject marks, gender, and part-time job status.

Algorithm Used: Random Forest Classifier

Technology Used: Python, Pandas, Scikit-learn, Streamlit.
""")