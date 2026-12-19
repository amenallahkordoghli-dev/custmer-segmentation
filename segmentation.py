import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy import stats

df=pd.read_csv("marketing_campaign.csv",sep="\t")
#print(df.head())
#print(df.shape)
#print(df.isnull().sum())
df.drop(columns=["ID","Z_CostContact","Z_Revenue"])
df["Income"]=df["Income"].fillna(df["Income"].mean())
#print("Dublicates: ", df.duplicated().sum())
#sns.boxplot(x=df["Income"])
#plt.show()
df["TotalSpent"]=(
    df["MntWines"]+df["MntFruits"]+df["MntMeatProducts"]+df["MntFishProducts"]+df["MntSweetProducts"]+df["MntGoldProds"]    
)
df["TotalPurchases"] = (
    df["NumWebPurchases"] +
    df["NumCatalogPurchases"] +
    df["NumStorePurchases"]
)

# Total children
df["TotalChildren"] = df["Kidhome"] + df["Teenhome"]
df=pd.get_dummies(
    df,columns=["Education","Marital_Status"],
    drop_first=True,
    dtype=int
)
features = [
    "Income",
    "Recency",
    "TotalSpent",
    "TotalPurchases",
    "TotalChildren",
    "NumWebVisitsMonth",
    "NumDealsPurchases"
]

Q1 = df[features].quantile(0.25)
Q3 = df[features].quantile(0.75)

IQR = Q3 - Q1
mask = ~((df[features] < Q1 - 1.5*IQR) | (df[features] > Q3 + 1.5*IQR)).any(axis=1)
df = df[mask].reset_index(drop=True)   
#lower = Q1 - 1.5 * IQR
#upper = Q3 + 1.5 * IQR

#print("Lower:", lower)
#print("Upper:", upper)

#print(df[(df["Income"] < lower) | (df["Income"] > upper)])

scalar=StandardScaler()
X=scalar.fit_transform(df.select_dtypes(include=np.number))

X = df[features]
#plt.figure(figsize=(10,7))
"""sns.heatmap(
    X.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Matrix")
plt.show()
"""
scaler=StandardScaler()
x_scaled=scaler.fit_transform(X)

"""inertia=[]
for k in range(1,11):
    kmeans=KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    kmeans.fit(x_scaled)
    inertia.append(kmeans.inertia_)
    """
#plt.plot(range(1,11),inertia, marker="o")
#plt.xlabel("Nember of clusters")
#plt.ylabel("Inertia")
#plt.title("Elbow Method")
#plt.show()

"""for k in range(2,11):
    kmeans=KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    labels=kmeans.fit_predict(x_scaled)
    score=silhouette_score(x_scaled,labels)
    print(f"k={k}, silhouette Score={score:.3f}")
"""
#on a choisi nbre cluster= 2

kmeans=KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)
df["Cluster"]=kmeans.fit_predict(x_scaled)


"""print(df["Cluster"].value_counts())
sns.countplot(data=df, x="Cluster")
plt.title("Custom Distribution by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Number of Customers")
plt.show()"""
#cluster_analysis = df.groupby("Cluster")[features].mean()

#print(cluster_analysis)

pca=PCA(n_components=2)
X_pca=pca.fit_transform(x_scaled)
plt.figure(figsize=(10,6))
sns.scatterplot(
   x=X_pca[:,0] ,
   y=X_pca[:,1],
   hue=df["Cluster"],
   palette="Set1"
)
plt.title("Customer Segmentation using K-Means")
plt.xlabel("Principale Compoent 1")
p=plt.ylabel("Principale Component 2")
plt.show()

