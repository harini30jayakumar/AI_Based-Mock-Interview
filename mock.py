import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,mean_squared_error
from sklearn.linear_model import LinearRegression

AI_Mock=pd.read_excel('/content/AI_Mock.xlsx')

AI_Mock
AI_Mock.describe()

#data_visualization
plt.hist(AI_Mock['score'],color='purple',edgecolor='black')
plt.title('histogram sample plot')
plt.xlabel('label1')
plt.ylabel('label2')
plt.grid(True)
plt.show()
plt.pie(AI_Mock['score'])
plt.title('pie sample plot')
plt.xlabel('label1')
plt.ylabel('label2')
plt.grid(True)
plt.show()
sns.kdeplot(AI_Mock['Question_ID'],fill=True)
plt.xticks(rotation=45)
plt.show()
sns.boxplot(AI_Mock['score'],fill=True)
plt.xticks(rotation=45)
plt.show()

sns.boxplot(AI_Mock['Resume_Keyword'],fill=True,color='red')
plt.xticks(rotation=45)
plt.show()
# Two dimensioanl visualization
# Bar plot
plt.bar(AI_Mock['Resume_Keyword'],AI_Mock['score'],color='Green')
plt.title("Bar plot")
plt.xlabel("Resume_Keyword")
plt.ylabel("score")
plt.show()
#line plot
plt.plot(AI_Mock['Resume_Keyword'],AI_Mock['score'],color='blue')
plt.title("Line plot")
plt.xlabel("AI_Mock")
plt.ylabel("Resume_keyword")
plt.show()
import pandas as pd
import re
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import nltk
nltk.download('punkt_tab')
# Lowercasing
AI_Mock['Category'].apply(lambda x: x.lower())
# Removing punctuation and special characters
AI_Mock['Category'].apply(lambda x: re.sub(r'[^\w\s]','',x))






 # Tokenization
 AI_Mock['Category'].apply(lambda x: word_tokenize(x))
 # Remove stop words:
import nltk
nltk.download('stopwords')
stop_words=set(stopwords.words('english'))
AI_Mock['Category'].apply(lambda x: [word for word in x if word not in stop_words])
# Stemming:
ps=PorterStemmer()
AI_Mock['Category']=AI_Mock['Category'].apply(lambda x: [ps.stem(word) for word in x])
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
AI_Mock.info()
# 1.Label Encoding (ham -> 0, spam -> 1)
label_encoder=LabelEncoder()
AI_Mock['Category']=AI_Mock['Category'].apply(lambda x: ' '.join(x))
AI_Mock['Category']=label_encoder.fit_transform(AI_Mock['Category'])
AI_Mock['Question']=AI_Mock['Question'].apply(lambda x: ' '.join(x))
AI_Mock['Question']=label_encoder.fit_transform(AI_Mock['Question'])
AI_Mock['Question']=AI_Mock['Question'].apply(lambda x: ' '.join(x))
AI_Mock['Question']=label_encoder.fit_transform(AI_Mock['Question'])
AI_Mock['Answer']=AI_Mock['Answer'].apply(lambda x: ' '.join(x))
AI_Mock['Answer']=label_encoder.fit_transform(AI_Mock['Answer'])
AI_Mock['Difficulty_Level']=AI_Mock['Difficulty_Level'].apply(lambda x: ' '.join(x))
AI_Mock['Difficulty_Level']=label_encoder.fit_transform(AI_Mock['Difficulty_Level'])
AI_Mock['Job_Role']=AI_Mock['Job_Role'].apply(lambda x: ' '.join(x))
AI_Mock['Job_Role']=label_encoder.fit_transform(AI_Mock['Job_Role'])
AI_Mock['Industry']=AI_Mock['Industry'].apply(lambda x: ' '.join(x))
AI_Mock['Industry']=label_encoder.fit_transform(AI_Mock['Industry'])
AI_Mock['Resume_Keyword']=AI_Mock['Resume_Keyword'].apply(lambda x: ' '.join(x))
AI_Mock['Resume_Keyword']=label_encoder.fit_transform(AI_Mock['Resume_Keyword'])
AI_Mock['HR_Competency']=AI_Mock['HR_Competency'].apply(lambda x: ' '.join(x))
AI_Mock['HR_Competency']=label_encoder.fit_transform(AI_Mock['HR_Competency'])
AI_Mock['Category']
#Load the AI_Mock datasets
x=AI_Mock.drop(columns=['Category'])
y=AI_Mock['Category']
# Split the data into training and testing sets
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
x_train
y_train
x_train.shape
y_train.shape
x_test
y_test
x_test.shape
y_test.shape
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score,mean_squared_error
from sklearn.linear_model import LinearRegression
# Load the AI_Mock Dataset
x=AI_Mock.drop(columns=['Category'])
y=AI_Mock['Category']
# Split the data into training and testing sets
x_Category_train,x_Category_test,y_Category_train,y_Category_test=train_test_split(x,y,test_size=0.2,random_state=42)
#Linear Regression Model
linear_model=LinearRegression()
linear_model.fit(x_Category_train,y_Category_train)
# Predicting on test data
y_pred=linear_model.predict(x_Category_test)
#Calculating Mean Squared Error
mse=mean_squared_error(y_Category_test,y_pred)
print(f"Linear Regression - Mean Squared Error: {mse}")
#Logistic Regression Model
logistic_model=LogisticRegression()
logistic_model.fit(x_Category_train,y_Category_train)
# Predicting on test data
y_pred=linear_model.predict(x_Category_test)
#Calculating Mean Squared Error
mse=mean_squared_error(y_Category_test,y_pred)
print(f"Logistic Regression - Mean Squared Error: {mse}")
# Save the model using pickle
with open('logistic_model.pkl', 'wb') as file:
    pickle.dump(logistic_model, file)
    def predict_category():
        print("Enter the following details for prediction:")
    try:
        question = input("Question (as text): ")
        answer = input("Answer (as text): ")
        difficulty = input("Difficulty Level: ")
        job_role = input("Job Role: ")
        industry = input("Industry: ")
        keyword = input("Resume Keyword: ")
        competency = input("HR Competency: ")
        score = float(input("Score (numeric): "))
        question_id = int(input("Question ID: "))
        expected_len = int(input("Expected Answer Length): "))

        # Encode inputs
        encoded = {
            'Question': label_encoder.transform([question])[0],
            'Answer': label_encoder.transform([answer])[0],
            'Difficulty_Level': label_encoder.transform([difficulty])[0],
            'Job_Role': label_encoder.transform([job_role])[0],
            'Industry': label_encoder.transform([industry])[0],
            'Resume_Keyword': label_encoder.transform([keyword])[0],
            'HR_Competency': label_encoder.transform([competency])[0],
            'score': score,
            'Question_ID': question_id,
            'Expected_Answer_Length': expected_len
        }

        user_df = pd.DataFrame([encoded])
        loaded_model = joblib.load('category_model.pkl')
        prediction = loaded_model.predict(user_df)[0]

        print(f"\nPredicted Category (encoded): {prediction}")
    except Exception as e:
        print("Error in input or prediction:", e)

# Run prediction
predict_category()
import pandas as pd

# Load the dataset
df = pd.read_excel('/content/AI_Mock.xlsx')  # Replace with your actual CSV filename

def get_questions_by_category():
    category_input = input("Enter the Category name (as text): ").strip().lower()

    try:
        # Filter matching questions based on category
        matched_rows = df[df['Category'].str.lower() == category_input]

        if matched_rows.empty:
            print(f"No questions found for category: {category_input}")
        else:
            print(f"\nFound {len(matched_rows)} questions for category '{category_input}':\n")
            questions_to_show = matched_rows[['Question', 'Answer']].head(2)
            for i, row in questions_to_show.iterrows():
                print(f"Q{i+1}: {row['Question']}")
                print(f"A{i+1}: {row['Answer']}\n")

    except Exception as e:
        print("Error occurred while fetching questions:", e)

# Run function
get_questions_by_category()