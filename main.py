# Please write your code for the best performing system here ...
#Imports

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.multioutput import MultiOutputClassifier
import lightgbm as lgb
import seaborn as sns
import matplotlib.pyplot as plt

#Exploring Data

df=pd.read_csv("/content/Hazards_LABELLED_TRAIN.csv")
test=pd.read_csv("/content/Hazards_UNLABELLED_TEST.csv")
print("Shape of DataFrame: ",df.shape)
print("Shape of Test data: ", test.shape)
print("DataFrame:", df.head)

#Data Preprocessing

df=df.drop_duplicates(keep="first")
y = df[["hazard-type","product-category"]]
X=df.drop(columns=["hazard-type","product-category"],axis=1)

#Exploratory Data Analysis

print("Distribution of Hazard Type variable")
sns.countplot(x='hazard-type', data=df)
plt.title('Target Variable Distribution')
plt.xticks(rotation=90)
plt.show()

#Feature Engineering

categorical_features=["year","month","day","country"]
text_features=["title","text"]
encoder_hazard = LabelEncoder()
encoder_product = LabelEncoder()
y['hazard-type'] = encoder_hazard.fit_transform(y['hazard-type'])
y['product-category'] = encoder_product.fit_transform(y['product-category'])
preprocessor = ColumnTransformer(transformers=[
    ('cat',OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1), categorical_features),
    ('title_tfidf', CountVectorizer(max_features=2000), 'title'),
    ('text_tfidf', CountVectorizer(max_features=8000), 'text')
])
X=preprocessor.fit_transform(X)
test_df=test.copy()
test=preprocessor.transform(test_df)

#Model Building

model=lgb.LGBMClassifier(verbose=-1)
m=MultiOutputClassifier(model)
m.fit(X,y)
y_pred=m.predict(test)
y_pred_hazard = encoder_hazard.inverse_transform(y_pred[:,0])
submission = test_df[['ID']].copy()
submission['hazard'] = y_pred_hazard
submission.to_csv('preds.csv', index=False)
print("Submission file 'preds.csv' created!")
