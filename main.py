import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
n_users = 500
data = {
    'Days_Since_Last_Login': np.random.randint(0, 30, n_users),
    'Average_Session_Duration': np.random.randint(5, 60, n_users),
    'Number_of_Workouts': np.random.randint(0, 20, n_users),
    'App_Usage_Frequency': np.random.randint(1, 7, n_users), # 1-7 representing daily to never
    'Churned': np.random.choice([0, 1], n_users, p=[0.8, 0.2]) # 80% not churned, 20% churned
}
df = pd.DataFrame(data)
# --- 2. Data Analysis and Preprocessing ---
#No significant cleaning needed for synthetic data.  Feature scaling could be added for more robust models.
#Split data into training and testing sets
X = df.drop('Churned', axis=1)
y = df['Churned']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# --- 3. Model Training and Evaluation ---
#Train a simple logistic regression model (can be replaced with more complex models)
model = LogisticRegression()
model.fit(X_train, y_train)
#Make predictions on the test set
y_pred = model.predict(X_test)
#Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
print(f"Model Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")
# --- 4. Visualization ---
#Visualize feature importance (example using coefficients from Logistic Regression)
feature_importance = pd.DataFrame({'Feature': X.columns, 'Importance': model.coef_[0]})
feature_importance = feature_importance.sort_values(by='Importance', ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance)
plt.title('Feature Importance in Churn Prediction')
plt.xlabel('Importance (Coefficient)')
plt.ylabel('Feature')
plt.tight_layout()
#Save the plot to a file
output_filename = 'feature_importance.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")