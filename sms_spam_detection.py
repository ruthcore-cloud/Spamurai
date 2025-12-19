import numpy as np
import pandas as pd
df=pd.read_csv("spam.csv", encoding="latin-1")
#print(df.sample(5))
#print(df.shape)
'''steps'''
# 1. Data cleaning
# 2. EDA
# 3. Text Preprocessing
# 4. Model building
# 5. Evaluation
# 6. Improvement
# 7. Website
# 8. Deploy

'''DATA CLEANING'''
#df.info() #checking unnamed missing vals 
#since values in last 3 columns are missing we drop it
df.drop(columns=["Unnamed: 2","Unnamed: 3","Unnamed: 4"],inplace=True)#Removes 3 useless columns
#print(df.sample(5))
#renaming the cfolumns
df.rename(columns={'v1':'target','v2':'text'},inplace=True)#inplace=True means:the original df is modified
#print(df.sample(5))

from sklearn.preprocessing import LabelEncoder 
encoder =LabelEncoder() #Creates an object that converts categorical labels → numbers
encoder.fit_transform(df["target"]) #Looks at unique values in df["target"],Sorts them alphabetically, Assigns integers starting from 0
df["target"]=encoder.fit_transform(df["target"])

#missing values check
#print(df.isnull().sum())
#check for duplicate values 
#print(df.duplicated().sum())#we get 403

#removing the duplicates 
df=df.drop_duplicates(keep="first")
#print(df.duplicated().sum())#now 0 after removingg
#print(df.shape)

'''EDA-exploratory dat analysis'''
#print(df["target"].value_counts())

import matplotlib.pyplot as plt
plt.figure()
plt.pie(df["target"].value_counts(),labels=["ham","spam"],autopct="%0.2f")
#plt.show() #data is imbalanced from output

import nltk # is a leading Python library for Natural Language Processing (NLP)


 #sentence boundary detection
df["num_characters"]=df["text"].apply(len)#fetches no, of char in a line 
df["num_words"]=df["text"].apply(lambda x:len(nltk.word_tokenize(x)))#fetch no of words in a line
df["num_sentences"]=df["text"].apply(lambda x:len(nltk.sent_tokenize(x)))#fetch no of sentence in a line
df[['num_characters','num_words','num_sentences']].describe()
df[df['target'] == 0][['num_characters','num_words','num_sentences']].describe()#ham 
df[df['target'] == 1][['num_characters','num_words','num_sentences']].describe()#spam

import matplotlib.pyplot as plt
import seaborn as sns #data visualization library for creating attractive and informative statistical graphics
plt.figure(figsize=(12,6))
sns.histplot(df[df["target"]==0]["num_characters"])#ham
sns.histplot(df[df['target'] == 1]['num_characters'],color='red')#spam
plt.figure(figsize=(12,6))
sns.histplot(df[df['target'] == 0]['num_words'])
sns.histplot(df[df['target'] == 1]['num_words'],color='red')
# plt.show()
sns.pairplot(df,hue="target") #takes all numeric columns in df,plots every feature against every other feature,shows distributions on the diagonal,color-codes points using target
#plt.show()
plt.figure()
sns.heatmap(df.select_dtypes(include="number").corr(),annot=True)
#plt.show()

'''3. Data Preprocessing
Lower case
Tokenization
Removing special characters
Removing stop words and punctuation
Stemming'''

from nltk.corpus import stopwords
stopwords.words("english")
import string
string.punctuation
from nltk.stem.porter import PorterStemmer
ps=PorterStemmer()

def transform_text(text):
    text = text.lower() #Lower case
    text = nltk.word_tokenize(text)#Tokenization
    
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    
    text = y[:]
    y.clear()
    
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
            
    text = y[:]
    y.clear()
    
    for i in text:
        y.append(ps.stem(i))
    
            
    return " ".join(y)

df['transformed_text'] = df['text'].apply(transform_text)

# checking print(df.head(5))
from wordcloud import WordCloud
wc= WordCloud(width=500,height=500,min_font_size=10,background_color="white")
spam_wc=wc.generate(df[df["target"]==1]["transformed_text"].str.cat(sep=" "))

plt.figure(figsize=(15,6))
plt.imshow(spam_wc)
ham_wc = wc.generate(df[df['target'] == 0]['transformed_text'].str.cat(sep=" "))
plt.figure(figsize=(15,6))
plt.imshow(ham_wc)

#plt.show()
from collections import Counter


# Spam
spam_corpus = []
for msg in df[df["target"] == 1]["transformed_text"].tolist():
    for word in msg.split():
        spam_corpus.append(word)

spam_counts = Counter(spam_corpus)
spam_df = pd.DataFrame(spam_counts.most_common(30), columns=['word', 'count'])

plt.figure(figsize=(15,6))
sns.barplot(x='word', y='count', data=spam_df, hue='word', palette='viridis', dodge=False, legend=False)
plt.xticks(rotation=90)
plt.ylabel("Count")
plt.xlabel("Words")
plt.title("Top 30 Spam Words")

# Ham
ham_corpus = []
for msg in df[df['target'] == 0]['transformed_text'].tolist():
    for word in msg.split():
        ham_corpus.append(word)

ham_counts = Counter(ham_corpus)
ham_df = pd.DataFrame(ham_counts.most_common(30), columns=['word', 'count'])

plt.figure(figsize=(15,6))
sns.barplot(x='word', y='count', data=ham_df, hue='word', palette='magma', dodge=False, legend=False)
plt.xticks(rotation=90)
plt.ylabel("Count")
plt.xlabel("Words")
plt.title("Top 30 Ham Words")
#plt.show()

'''4. Model Building'''
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
cv=CountVectorizer()
tfidf=TfidfVectorizer(max_features=3000)
x=tfidf.fit_transform(df["transformed_text"]).toarray()
#print(x.shape)#(number of sms, number of words) output:(5169,6708)
#from sklearn.preprocessing import MinMaxScaler
#scaler=MinMaxScaler()
#x=scaler.fit_transform(x)
#appending the num_character col to x
x=np.hstack((x,df["num_characters"].values.reshape(-1,1)))
y=df["target"].values
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=2)
from sklearn.naive_bayes import GaussianNB,MultinomialNB,BernoulliNB
from sklearn.metrics import accuracy_score,confusion_matrix,precision_score
gnb=GaussianNB()
mnb=MultinomialNB()
bnb=BernoulliNB()
gnb.fit(x_train,y_train)
y_pred1=gnb.predict(x_test)
#print(accuracy_score(y_test,y_pred1))
#print(confusion_matrix(y_test,y_pred1))
#print(precision_score(y_test,y_pred1))

mnb.fit(x_train,y_train)
import pickle
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))
pickle.dump(mnb, open("model.pkl", "wb"))

y_pred2=mnb.predict(x_test)
#print(accuracy_score(y_test,y_pred2))
#print(confusion_matrix(y_test,y_pred2))
#print(precision_score(y_test,y_pred2))

bnb.fit(x_train,y_train)
y_pred3=bnb.predict(x_test)
#print(accuracy_score(y_test,y_pred3))
#print(confusion_matrix(y_test,y_pred3))
#print(precision_score(y_test,y_pred3))
'''output:0.8762088974854932
[[793 103]
 [ 25 113]]
0.5231481481481481
0.9593810444874274
[[896   0]
 [ 42  96]]
1.0
0.9700193423597679
[[893   3]
 [ 28 110]]
0.9734513274336283'''
#since precision score is 1.0 in mnb we are carrying forward with mnb
#tfidf-->mnb
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier

svc = SVC(kernel='sigmoid', gamma=1.0)
knc = KNeighborsClassifier()
mnb = MultinomialNB()
dtc = DecisionTreeClassifier(max_depth=5)
lrc = LogisticRegression(solver='liblinear', penalty='l1')
rfc = RandomForestClassifier(n_estimators=50, random_state=2)
abc = AdaBoostClassifier(n_estimators=50, random_state=2)
bc = BaggingClassifier(n_estimators=50, random_state=2)
etc = ExtraTreesClassifier(n_estimators=50, random_state=2)
gbdt = GradientBoostingClassifier(n_estimators=50,random_state=2)
xgb = XGBClassifier(n_estimators=50,random_state=2)

clfs = {
    'SVC' : svc,
    'KN' : knc, 
    'NB': mnb, 
    'DT': dtc, 
    'LR': lrc, 
    'RF': rfc, 
    'AdaBoost': abc, 
    'BgC': bc, 
    'ETC': etc,
    'GBDT':gbdt,
    'xgb':xgb
}

def train_classifier(clf,x_train,y_train,x_test,y_test):
    clf.fit(x_train,y_train)
    y_pred = clf.predict(x_test)
    accuracy = accuracy_score(y_test,y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    
    return accuracy,precision

train_classifier(svc,x_train,y_train,x_test,y_test)
accuracy_scores = []
precision_scores = []

for name,clf in clfs.items():
    
    current_accuracy,current_precision = train_classifier(clf, x_train,y_train,x_test,y_test)
    
    #print("For ",name)
    #print("Accuracy - ",current_accuracy)
    #print("Precision - ",current_precision)
    
    accuracy_scores.append(current_accuracy)
    precision_scores.append(current_precision)
performance_df = pd.DataFrame({'Algorithm':clfs.keys(),'Accuracy':accuracy_scores,'Precision':precision_scores}).sort_values('Precision',ascending=False)
#print(performance_df)
'''output:   Algorithm  Accuracy  Precision
1         KN  0.900387   1.000000
2         NB  0.959381   1.000000
5         RF  0.971954   1.000000
8        ETC  0.972921   0.982456
0        SVC  0.972921   0.974138
10       xgb  0.974855   0.951613
4         LR  0.951644   0.940000
9       GBDT  0.952611   0.923810
7        BgC  0.958414   0.862595
3         DT  0.936170   0.846154
6   AdaBoost  0.924565   0.840909'''

performance_df1 = pd.melt(performance_df, id_vars = "Algorithm")
#print(performance_df1)
sns.catplot(x = 'Algorithm', y='value', 
               hue = 'variable',data=performance_df1, kind='bar',height=5)
plt.ylim(0.5,1.0)
plt.xticks(rotation='vertical')
#plt.show()
temp_df = pd.DataFrame({'Algorithm':clfs.keys(),'Accuracy_max_ft_3000':accuracy_scores,'Precision_max_ft_3000':precision_scores}).sort_values('Precision_max_ft_3000',ascending=False)
temp_df = pd.DataFrame({'Algorithm':clfs.keys(),'Accuracy_scaling':accuracy_scores,'Precision_scaling':precision_scores}).sort_values('Precision_scaling',ascending=False)
new_df = performance_df.merge(temp_df,on='Algorithm')
new_df_scaled = new_df.merge(temp_df,on='Algorithm')
temp_df = pd.DataFrame({'Algorithm':clfs.keys(),'Accuracy_num_chars':accuracy_scores,'Precision_num_chars':precision_scores}).sort_values('Precision_num_chars',ascending=False)
new_df_scaled.merge(temp_df,on='Algorithm')
#print(new_df_scaled)
# Voting Classifier
svc = SVC(kernel='sigmoid', gamma=1.0, probability=True, class_weight='balanced')
mnb = MultinomialNB()
etc = ExtraTreesClassifier(n_estimators=50, random_state=2)

from sklearn.ensemble import VotingClassifier
voting = VotingClassifier(estimators=[('svm', svc), ('nb', mnb), ('et', etc)],voting='soft')
voting.fit(x_train,y_train)
y_pred = voting.predict(x_test)
#print("Accuracy",accuracy_score(y_test,y_pred))
#print("Precision",precision_score(y_test,y_pred))
# Applying stacking
estimators=[('svm', svc), ('nb', mnb), ('et', etc)]
final_estimator = RandomForestClassifier(class_weight='balanced', random_state=2)
from sklearn.ensemble import StackingClassifier
clf = StackingClassifier(estimators=estimators, final_estimator=final_estimator)
clf.fit(x_train,y_train)
y_pred = clf.predict(x_test)
#print(np.unique(y_pred, return_counts=True))
#print("Accuracy",accuracy_score(y_test,y_pred))
#print("Precision",precision_score(y_test,y_pred))
import pickle
pickle.dump(tfidf,open('vectorizer.pkl','wb'))
pickle.dump(clf,open('model.pkl','wb'))
print(mnb.classes_)
