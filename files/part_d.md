# Prompt AI Task — Logistic Regression on SUV Dataset

## Prompt Used
"Explain Logistic Regression with Python example using sklearn on SUV dataset."

---

## AI Output 

### Explanation
Logistic Regression is a supervised machine learning algorithm used for classification problems. It predicts the probability of a binary outcome (0 or 1) using the sigmoid function. The output is a probability value between 0 and 1, which is then converted into a class label based on a threshold.

It is commonly used for problems like purchase prediction, spam detection, and medical diagnosis.

---

### Python Code Example

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("suv_purchase_data.csv")

# Preprocessing
if 'Gender' in df.columns:
    le = LabelEncoder()
    df['Gender'] = le.fit_transform(df['Gender'])

X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model training
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
