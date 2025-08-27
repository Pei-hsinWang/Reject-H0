import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import cosine
data_file = 'data'
# 加载用户、电影、评分数据
users = pd.read_csv(data_file+'/users.dat', sep='::', header=None, 
                   names=['UserID', 'Gender', 'Age', 'Occupation', 'Zip-code'], 
                   engine='python', encoding='latin1')

movies = pd.read_csv(data_file+'/movies.dat', sep='::', header=None, 
                    names=['MovieID', 'Title', 'Genres'], 
                    engine='python', encoding='latin1')

ratings = pd.read_csv(data_file+'/ratings.dat', sep='::', header=None, 
                     names=['UserID', 'MovieID', 'Rating', 'Timestamp'], 
                     engine='python', encoding='latin1')
# 合并数据
data = pd.merge(pd.merge(ratings, users), movies) # 自动识别链接键，进行三表内链接，先按UserID链接，再按MovieID链接
data['Timestamp'] = pd.to_datetime(data['Timestamp'], unit='s')  # 时间戳转为可读时间



print(f"数据集信息：{data.info()}")

print(f"数据集前5行：\n{data.head()}")
#-------------------
# 2. 用户画像构建
# -------------------
# 用户活跃度（按评分次数统计）
user_activity = data.groupby('UserID')['Rating'].count().reset_index(name='ActiveScore')

# 用户评分分布（平均分、最大分、最小分）
user_rating_stats = data.groupby('UserID')['Rating'].agg(['mean', 'max', 'min']).reset_index()
user_rating_stats.columns = ['UserID', 'AvgRating', 'MaxRating', 'MinRating']

# 合并用户画像
user_profile = pd.merge(user_activity, user_rating_stats, on='UserID')

# 添加人口统计信息
user_profile = pd.merge(user_profile, data[['UserID', 'Gender', 'Age', 'Occupation']].drop_duplicates(), on='UserID')

# 设置中文字体和图形样式
config = {
    "font.family": "serif",
    "font.serif": ["SimSun"],
    "font.size": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 0.8,
    "errorbar.capsize": 2,
    "axes.unicode_minus": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "mathtext.fontset": "stix",
    "text.usetex": False,
}
plt.rcParams.update(config)

def visualize_user_profiles():
    """
    用户画像可视化分析
    """
    fig = plt.figure(figsize=(15, 12))
    
    # 1. 用户活跃度分布
    plt.subplot(2, 3, 1)
    plt.hist(user_profile['ActiveScore'], bins=50, edgecolor='black', alpha=0.7,color='#ff6f91')
    plt.xlabel('评分次数')
    plt.ylabel('用户数量')
    plt.title('用户活跃度分布')
    plt.yscale('log')  # 使用对数刻度更好地显示分布
    plt.grid(True, alpha=0.3)
    
    # 2. 用户平均评分分布
    plt.subplot(2, 3, 2)
    plt.hist(user_profile['AvgRating'], bins=30, edgecolor='black', alpha=0.7,color='#ffc75f')
    plt.xlabel('平均评分')
    plt.ylabel('用户数量')
    plt.title('用户平均评分分布')
    plt.grid(True, alpha=0.3)
    
    # 3. 性别分布
    plt.subplot(2, 3, 3)
    gender_counts = user_profile['Gender'].value_counts()
    plt.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', startangle=90)
    plt.title('用户性别分布')
    
    # 4. 年龄分布
    plt.subplot(2, 3, 4)
    age_mapping = {
        1: "Under 18", 18: "18-24", 25: "25-34", 35: "35-44",
        45: "45-49", 50: "50-55", 56: "56+"
    }
    user_profile['AgeGroup'] = user_profile['Age'].map(age_mapping)
    age_counts = user_profile['AgeGroup'].value_counts()
    bars = plt.bar(range(len(age_counts)), age_counts.values,color='#008f7a')
    plt.xlabel('年龄组')
    plt.ylabel('用户数量')
    plt.title('用户年龄分布')
    plt.xticks(range(len(age_counts)), age_counts.index, rotation=45)
    plt.grid(True, alpha=0.3)
    
    # 5. 职业分布（前10）
    plt.subplot(2, 3, 5)
    occupation_counts = user_profile['Occupation'].value_counts().nlargest(10)
    plt.bar(range(len(occupation_counts)), occupation_counts.values,color='#d65db1')
    plt.xlabel('职业代码')
    plt.ylabel('用户数量')
    plt.title('用户职业分布（前10）')
    plt.grid(True, alpha=0.3)
    
    # 6. 活跃度与平均评分关系
    plt.subplot(2, 3, 6)
    # 使用采样避免点太多导致图形混乱
    sample_data = user_profile.sample(n=min(1000, len(user_profile)))
    plt.scatter(sample_data['ActiveScore'], sample_data['AvgRating'], alpha=0.5,color ='#845ec2')
    plt.xlabel('评分次数（活跃度）')
    plt.ylabel('平均评分')
    plt.title('活跃度 vs 平均评分')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 打印统计信息
    print("用户画像统计信息:")
    print("=" * 50)
    print(f"总用户数: {len(user_profile)}")
    print(f"平均活跃度: {user_profile['ActiveScore'].mean():.2f}")
    print(f"活跃度中位数: {user_profile['ActiveScore'].median():.2f}")
    print(f"平均评分: {user_profile['AvgRating'].mean():.2f}")
    print(f"评分标准差: {user_profile['AvgRating'].std():.2f}")
    
    print("\n性别分布:")
    print(user_profile['Gender'].value_counts())
    
    print("\n年龄分布:")
    print(user_profile['Age'].value_counts().sort_index())
    
    print("\n最活跃的10个用户:")
    top_active = user_profile.nlargest(10, 'ActiveScore')[['UserID', 'ActiveScore', 'AvgRating']]
    print(top_active.to_string(index=False))

# 调用函数进行可视化
visualize_user_profiles()