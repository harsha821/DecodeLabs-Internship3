# Customer Segmentation Using PCA and K-Means Clustering

## Project Overview

Customer Segmentation is the process of dividing customers into distinct groups based on purchasing behavior, spending patterns, and shopping characteristics. Businesses use customer segmentation to improve marketing strategies, personalize customer experiences, increase sales, and enhance customer retention.

This project applies Unsupervised Machine Learning techniques, specifically Principal Component Analysis (PCA) and K-Means Clustering, to discover hidden customer groups within an e-commerce dataset. The resulting customer segments are transformed into actionable business personas that can support targeted marketing campaigns and strategic decision-making.

---

# Objectives

The primary objectives of this project are:

* Analyze customer purchasing behavior.
* Reduce high-dimensional data using PCA.
* Identify hidden customer groups using K-Means Clustering.
* Determine the optimal number of clusters using:

  * Elbow Method
  * Silhouette Score
* Create meaningful customer personas.
* Generate business recommendations for each customer segment.

---

# Dataset Information

### Dataset Name

E-Commerce Orders Dataset

### Dataset Size

* Records: 1200+
* Features: 14+

### Key Attributes

| Feature        | Description                |
| -------------- | -------------------------- |
| OrderID        | Unique order identifier    |
| CustomerID     | Unique customer identifier |
| ProductID      | Product purchased          |
| Quantity       | Number of items purchased  |
| TotalPrice     | Total transaction value    |
| ItemsInCart    | Number of items in cart    |
| CouponCode     | Applied coupon code        |
| ReferralSource | Traffic source             |
| TrackingNumber | Shipment tracking ID       |

---

# Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* OpenPyXL

---

# Machine Learning Concepts Used

### Unsupervised Learning

Unlike supervised learning, unsupervised learning does not require labeled target variables. The algorithm identifies hidden structures and patterns within the data.

### Principal Component Analysis (PCA)

PCA is a dimensionality reduction technique that transforms multiple correlated variables into a smaller set of uncorrelated components while preserving maximum information.

Benefits:

* Reduces dimensionality
* Improves visualization
* Removes redundancy
* Enhances clustering performance

### K-Means Clustering

K-Means is a centroid-based clustering algorithm that groups similar customers together.

Steps:

1. Select K clusters.
2. Initialize centroids.
3. Assign data points to nearest centroid.
4. Update centroids.
5. Repeat until convergence.

---

# Project Workflow

```text
Raw E-Commerce Dataset
            │
            ▼
Data Cleaning
            │
            ▼
Missing Value Treatment
            │
            ▼
Customer Level Aggregation
            │
            ▼
Feature Selection
            │
            ▼
Feature Scaling
(StandardScaler)
            │
            ▼
PCA Dimensionality Reduction
            │
            ▼
Elbow Method
            │
            ▼
Silhouette Analysis
            │
            ▼
Optimal Cluster Selection
            │
            ▼
K-Means Clustering
            │
            ▼
Customer Segments
            │
            ▼
Customer Personas
            │
            ▼
Business Recommendations
```

---

# Data Preprocessing

## Missing Value Handling

Missing values were handled using appropriate replacement strategies:

### CouponCode

```python
df["CouponCode"] = df["CouponCode"].fillna("NoCoupon")
```

### ReferralSource

```python
df["ReferralSource"] = df["ReferralSource"].fillna("Unknown")
```

### TrackingNumber

```python
df["TrackingNumber"] = df["TrackingNumber"].fillna("NotAvailable")
```

---

# Customer-Level Feature Engineering

Transaction-level records were transformed into customer-level insights.

Features created:

| Feature       | Description              |
| ------------- | ------------------------ |
| TotalQuantity | Total products purchased |
| TotalSpent    | Total money spent        |
| AvgCartSize   | Average cart size        |
| TotalOrders   | Number of orders placed  |

These features provide a comprehensive view of customer purchasing behavior.

---

# Feature Scaling

StandardScaler was applied to normalize numerical features.

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

Benefits:

* Removes scale differences
* Improves PCA performance
* Enhances clustering accuracy

---

# Principal Component Analysis (PCA)

PCA was applied to reduce dimensions and simplify visualization.

### Advantages

* Reduces computational complexity
* Removes redundant information
* Preserves maximum variance
* Improves clustering quality

The final dataset was reduced to:

* Principal Component 1
* Principal Component 2

allowing easy visualization of customer groups.

---

# Finding Optimal Number of Clusters

## Elbow Method

The Elbow Method measures Within Cluster Sum of Squares (WCSS).

A sharp bend in the graph indicates the optimal number of clusters.

### Formula

WCSS = Sum of Squared Distance Between Data Points and Centroid

---

## Silhouette Score

The Silhouette Score evaluates cluster quality.

Range:

* -1 → Poor clustering
* 0 → Overlapping clusters
* 1 → Perfect clustering

Formula:

```text
Silhouette Score =
(Mean Inter-Cluster Distance -
 Mean Intra-Cluster Distance)
/
Max(Inter, Intra Distance)
```

The cluster count with the highest Silhouette Score was selected as the optimal value of K.

---

# K-Means Clustering

After determining the optimal number of clusters, K-Means was applied to create customer segments.

```python
kmeans = KMeans(
    n_clusters=best_k,
    random_state=42
)
```

Each customer was assigned a cluster label representing a unique segment.

---

# Customer Personas

The resulting clusters were translated into actionable business personas.

### High Value Customers

Characteristics:

* High spending
* Frequent purchases
* Large cart sizes

Business Strategy:

* Premium membership
* VIP rewards
* Exclusive offers

---

### Frequent Buyers

Characteristics:

* Regular purchases
* Moderate spending

Business Strategy:

* Subscription plans
* Cross-selling
* Loyalty programs

---

### Budget Customers

Characteristics:

* Low spending
* Discount-sensitive

Business Strategy:

* Coupon campaigns
* Seasonal discounts
* Promotional bundles

---

### Low Engagement Customers

Characteristics:

* Rare purchases
* Low activity

Business Strategy:

* Email marketing
* Retargeting campaigns
* Personalized recommendations

---

# Visualizations Generated

The project generates the following visual outputs:

### PCA Scatter Plot

Visual representation of customer distribution after dimensionality reduction.

### Elbow Curve

Determines optimal cluster count.

### Silhouette Analysis

Validates clustering quality.

### Customer Segment Plot

Visualizes customer groups with different cluster labels.

### Cluster Summary Table

Displays average behavior metrics per segment.

---

# Business Impact

This project helps organizations:

* Understand customer behavior.
* Improve customer retention.
* Personalize marketing campaigns.
* Increase revenue through targeted promotions.
* Optimize customer acquisition costs.
* Improve customer lifetime value (CLV).

---
