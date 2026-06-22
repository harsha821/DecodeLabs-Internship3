

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA

from sklearn.cluster import KMeans

from sklearn.metrics import silhouette_score



df = pd.read_excel(r"C:\Users\harsh\Downloads\Dataset for Data Analytics.xlsx")

print("="*60)
print("DATASET INFORMATION")
print("="*60)

print(df.head())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())



df["CouponCode"] = df["CouponCode"].fillna("NoCoupon")

df["ReferralSource"] = df["ReferralSource"].fillna("Unknown")

df["TrackingNumber"] = df["TrackingNumber"].fillna("NotAvailable")



customer_df = df.groupby("CustomerID").agg({
    "Quantity":"sum",
    "TotalPrice":"sum",
    "ItemsInCart":"mean",
    "OrderID":"count"
}).reset_index()

customer_df.columns = [
    "CustomerID",
    "TotalQuantity",
    "TotalSpent",
    "AvgCartSize",
    "TotalOrders"
]

print("\nCustomer Dataset Shape:")
print(customer_df.shape)

print(customer_df.head())



X = customer_df.drop("CustomerID", axis=1)



scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)



pca = PCA()

X_pca = pca.fit_transform(X_scaled)

# Explained Variance

explained_variance = np.cumsum(
    pca.explained_variance_ratio_
)

print("\nCumulative Explained Variance:")
print(explained_variance)

# PCA 2 Components

pca_final = PCA(n_components=2)

X_pca_2d = pca_final.fit_transform(X_scaled)

print("\nOriginal Shape:", X_scaled.shape)
print("PCA Shape:", X_pca_2d.shape)



plt.figure(figsize=(8,6))

plt.scatter(
    X_pca_2d[:,0],
    X_pca_2d[:,1]
)

plt.title("PCA Projection")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.show()

==

wcss = []

for k in range(2,11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_pca_2d)

    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))

plt.plot(
    range(2,11),
    wcss,
    marker='o'
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.show()



print("\nSilhouette Scores")

sil_scores = []

for k in range(2,11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_pca_2d)

    score = silhouette_score(
        X_pca_2d,
        labels
    )

    sil_scores.append(score)

    print(
        f"K={k}  Score={score:.4f}"
    )

# Best Cluster

best_k = range(2,11)[
    np.argmax(sil_scores)
]

print("\nOptimal Clusters:", best_k)


kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

customer_df["Cluster"] = kmeans.fit_predict(
    X_pca_2d
)



plt.figure(figsize=(10,6))

sns.scatterplot(
    x=X_pca_2d[:,0],
    y=X_pca_2d[:,1],
    hue=customer_df["Cluster"],
    palette="Set1"
)

plt.title("Customer Segments")

plt.show()


cluster_summary = customer_df.groupby(
    "Cluster"
).agg({

    "TotalSpent":"mean",
    "TotalOrders":"mean",
    "TotalQuantity":"mean",
    "AvgCartSize":"mean"

}).round(2)

print("\nCluster Summary")

print(cluster_summary)



print("\n")
print("="*60)
print("CUSTOMER PERSONAS")
print("="*60)

for cluster in sorted(
    customer_df["Cluster"].unique()
):

    subset = customer_df[
        customer_df["Cluster"] == cluster
    ]

    avg_spend = subset["TotalSpent"].mean()

    avg_orders = subset["TotalOrders"].mean()

    print(f"\nCluster {cluster}")

    print(
        f"Average Spend: {avg_spend:.2f}"
    )

    print(
        f"Average Orders: {avg_orders:.2f}"
    )

    if avg_spend > customer_df["TotalSpent"].mean():

        print(
            "Persona: High Value Customers"
        )

    elif avg_orders > customer_df["TotalOrders"].mean():

        print(
            "Persona: Frequent Buyers"
        )

    else:

        print(
            "Persona: Budget Customers"
        )



customer_df.to_csv(
    "Customer_Segments.csv",
    index=False
)

print("\nCustomer Segments Saved")



print("\n")
print("="*60)
print("BUSINESS RECOMMENDATIONS")
print("="*60)

print("""
1. High Value Customers
   - Premium Membership
   - Exclusive Offers
   - Loyalty Rewards

2. Frequent Buyers
   - Cross Selling
   - Subscription Plans

3. Budget Customers
   - Discount Coupons
   - Seasonal Promotions

4. Low Engagement Customers
   - Retargeting Campaigns
   - Email Marketing
""")

print("\nProject Completed Successfully")
