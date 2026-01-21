import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import Binarizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

df = pd.read_csv(r"C:\Users\SAMADNYA\Desktop\DSBDA Project\US_graduate_schools_admission_parameters_dataset.csv")

df= df.drop('Serial No.', axis=1)

bi=Binarizer(threshold=0.75)
df["Chance of Admit "]= bi.fit_transform(df[['Chance of Admit ']])
                                        
X= df[['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA','Research']]
y= df['Chance of Admit ']
y= y.astype('int')

X_train, X_test, y_train, y_test= train_test_split(X, y, test_size=0.25, random_state=1)

model_lr= LogisticRegression(random_state=1, max_iter=1000)
# model_rf= RandomForestClassifier(random_state=1)

model_lr.fit(X_train, y_train)
# model_rf.fit(X_train, y_train)

from sklearn.preprocessing import StandardScaler

scaler= StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled= scaler.transform(X_test)
model_lr.fit(X_train_scaled, y_train)

lr_pred= model_lr.predict( X_test_scaled)
# rf_pred= model_rf.predict( X_test)

from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_predictions(y_test, lr_pred)
plt.title('logistic regression confusion metrics')
plt.show()
print(f"Accuracy is of lr is {accuracy_score(y_test, lr_pred)}")
print("Classification Report is ", classification_report(y_test, lr_pred))  #0.93

# ConfusionMatrixDisplay.from_predictions(y_test, rf_pred)
# plt.title('Random Forest')
# plt.show()
# print(f" Accuracy is {accuracy_score(y_test,rf_pred)}")
# print(classification_report(y_test,rf_pred))

#____________________________________________________________________________________
# Take user input properly
print("\nEnter your details to check admission eligibility:")

try:
    gre = float(input("GRE Score (out of 340): "))
    toefl = float(input("TOEFL Score (out of 120): "))
    uni_rating = float(input("University Rating (1 to 5): "))
    sop = float(input("SOP Strength (1 to 5): "))
    lor = float(input("LOR Strength (1 to 5): "))
    cgpa = float(input("CGPA (out of 10): "))
    research = int(input("Research Experience (1 for Yes, 0 for No): "))
except ValueError:
    print("Please enter only numeric values for all fields.")
    exit()

# Create a single-row DataFrame
user_input = pd.DataFrame([[gre, toefl, uni_rating, sop, lor, cgpa, research]],
    columns=['GRE Score', 'TOEFL Score', 'University Rating', 'SOP', 'LOR ', 'CGPA', 'Research'])

# Scale using the same scaler
user_input_scaled = scaler.transform(user_input)

# Predict
prediction = model_lr.predict(user_input_scaled)
prob = model_lr.predict_proba(user_input_scaled)[0][1]

# Output
print("\n🎓 Based on your profile:")
if prediction[0] == 1:
    print(f"✅ Congratulationssssssssss! Your are eligible to get admitted. (Chance: {prob*100:.2f}%)")
else:
    print(f"❌ Better Luck Next Time Dude !! (Chance: {prob*100:.2f}%)")

model_lr.fit(X_train_scaled, y_train)

import pickle

with open('model.pkl', 'wb') as f:
    pickle.dump(model_lr, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)


