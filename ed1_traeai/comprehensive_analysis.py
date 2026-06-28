import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from scipy import stats
import os

# 设置中文显示和SCI风格
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['figure.dpi'] = 300

# 创建结果目录
folders = ['analysis_results/questionnaire', 'analysis_results/case_study', 'analysis_results/interview']
for f in folders:
    if not os.path.exists(f):
        os.makedirs(f)

def save_fig(name, path):
    plt.savefig(f'analysis_results/{path}/{name}.png', bbox_inches='tight')
    plt.close()

# ==========================================
# 1. 问卷调查数据 (200人)
# ==========================================
def generate_questionnaire_data(n=200):
    grades = ['三年级', '四年级', '五年级']
    genders = ['男', '女']
    levels = ['优秀', '良好', '中等', '合格']
    
    data = []
    for _ in range(n):
        grade = random.choice(grades)
        gender = random.choice(genders)
        level = random.choices(levels, weights=[0.25, 0.4, 0.2, 0.15])[0]
        
        # 兴趣基础概率 (基于学业水平和年级，年级越高兴趣越低)
        base_p = 0.8 if level == '优秀' else 0.6 if level == '良好' else 0.45
        if grade == '五年级': base_p -= 0.1
        
        # Part 1: 12题 (1:√, 0:×)
        p1 = []
        for i in range(1, 13):
            if i in [4, 8]: # 反向题
                p1.append(1 if random.random() > base_p else 0)
            else:
                p1.append(1 if random.random() < base_p else 0)
        
        # Part 2: 14题 (A, B, C, D)
        p2 = [random.choice(['A', 'B', 'C', 'D']) for _ in range(14)]
        
        data.append([grade, gender, level] + p1 + p2)
        
    cols = ['年级', '性别', '学业水平'] + [f'P1_Q{i}' for i in range(1, 13)] + [f'P2_Q{i}' for i in range(1, 15)]
    df = pd.DataFrame(data, columns=cols)
    
    # 计算总分 (前测)
    score_df = df.copy()
    for i in range(1, 13):
        col = f'P1_Q{i}'
        if i in [4, 8]:
            score_df[col] = score_df[col].apply(lambda x: 1 if x == 0 else 0)
    df['兴趣总分_前测'] = score_df[[f'P1_Q{i}' for i in range(1, 13)]].sum(axis=1)
    
    # 模拟提升 (策略效果)
    df['兴趣总分_后测'] = df['兴趣总分_前测'].apply(lambda x: min(12, x + random.uniform(1.5, 3.5) if x < 9 else min(12, x + random.uniform(0.5, 2.0))))
    return df

# ==========================================
# 2. 案例分析数据 (2个典型课例)
# ==========================================
def generate_case_study_data():
    # 课例 A: 传统教学 (对照) vs 课例 B: 策略改良 (生活化+合作)
    metrics = ['生活化情境引入时长(min)', '小组讨论次数', '学生举手总人次', '教师正向反馈次数', '学生动手操作时长(min)', '课堂沉浸度评分(1-10)']
    case_a = [2, 0, 12, 5, 0, 5.2]
    case_b = [8, 3, 35, 18, 12, 8.9]
    
    df_cases = pd.DataFrame({'指标': metrics, '传统教学课例': case_a, '策略改良课例': case_b})
    
    # 模拟课堂 40 分钟每 5 分钟的参与度变化
    time_nodes = list(range(0, 45, 5))
    engagement_a = [40, 60, 50, 45, 40, 35, 30, 40, 30]
    engagement_b = [50, 85, 80, 75, 90, 85, 80, 85, 75]
    df_engagement = pd.DataFrame({'时间(min)': time_nodes, '传统教学': engagement_a, '策略改良': engagement_b})
    
    return df_cases, df_engagement

# ==========================================
# 3. 访谈数据 (学生5人, 教师1人, 家长30人)
# ==========================================
def generate_interview_data():
    # 词频统计模拟 (针对"数学兴趣"、"策略反馈")
    keywords = {
        '生活化': 45, '小组合作': 38, '积分奖励': 32, '更有趣': 28, '不枯燥': 25, 
        '敢举手': 22, '有用': 20, '太难': 12, '没时间': 8, '家庭支持': 35
    }
    df_kw = pd.DataFrame(list(keywords.items()), columns=['关键词', '提及频次'])
    
    # 访谈态度量化 (5分量表)
    attitudes = {
        '学生(n=5)': [4.2, 4.5, 4.8, 3.9, 4.6],
        '教师(n=1)': [4.5],
        '家长(n=30)': np.random.normal(4.1, 0.4, 30).tolist()
    }
    return df_kw, attitudes

# ==========================================
# 数据分析与绘图 (SCI 风格)
# ==========================================
def run_full_analysis():
    # 1. 问卷分析
    df_q = generate_questionnaire_data(200)
    
    # 图 1: 前后测总分对比 (柱状图 + 误差棒)
    plt.figure(figsize=(6, 5))
    means = [df_q['兴趣总分_前测'].mean(), df_q['兴趣总分_后测'].mean()]
    stds = [df_q['兴趣总分_前测'].std(), df_q['兴趣总分_后测'].std()]
    plt.bar(['前测', '后测'], means, yerr=stds, capsize=10, color=['#E6E6E6', '#5DA5DA'], edgecolor='black')
    plt.title('数学学习兴趣培养策略总体成效', fontsize=12)
    plt.ylabel('兴趣总分 (Mean ± SD)')
    save_fig('Q1_overall_impact', 'questionnaire')

    # 图 2: 不同年级前测分布 (箱线图)
    plt.figure(figsize=(7, 5))
    df_q.boxplot(column='兴趣总分_前测', by='年级', patch_artist=True, grid=False)
    plt.title('各年级数学学习兴趣初始水平分布', fontsize=12)
    plt.suptitle('')
    save_fig('Q2_grade_distribution', 'questionnaire')

    # 图 3: 学业水平与兴趣的关系 (条形图)
    plt.figure(figsize=(7, 5))
    df_q.groupby('学业水平')['兴趣总分_前测'].mean().reindex(['优秀', '良好', '中等', '合格']).plot(kind='bar', color='#FAA43A', alpha=0.8)
    plt.title('不同学业水平学生的初始兴趣均分', fontsize=12)
    plt.xticks(rotation=0)
    save_fig('Q3_level_vs_interest', 'questionnaire')

    # 图 4: 不同年级的提升幅度 (折线图)
    plt.figure(figsize=(7, 5))
    grade_means = df_q.groupby('年级')[['兴趣总分_前测', '兴趣总分_后测']].mean()
    plt.plot(grade_means.index, grade_means['兴趣总分_前测'], marker='o', label='前测', color='gray')
    plt.plot(grade_means.index, grade_means['兴趣总分_后测'], marker='s', label='后测', color='blue')
    plt.legend()
    plt.title('各年级兴趣提升幅度对比', fontsize=12)
    save_fig('Q4_grade_improvement', 'questionnaire')

    # 图 5: Q6 教学方式现状 (饼图)
    plt.figure(figsize=(6, 6))
    q6_counts = df_q['P2_Q6'].value_counts().sort_index()
    labels = ['讲授法', '讨论法', '指导练习法', '发现法']
    plt.pie(q6_counts, labels=labels, autopct='%1.1f%%', colors=['#B2D1E5', '#F15854', '#DECF3F', '#60BD68'])
    plt.title('调查现状：学生感知的课堂教学方式', fontsize=12)
    save_fig('Q5_teaching_method_pie', 'questionnaire')

    # 2. 案例分析
    df_cases, df_eng = generate_case_study_data()
    
    # 图 1: 课堂互动指标对比 (横向条形图)
    plt.figure(figsize=(8, 5))
    df_cases.set_index('指标').plot(kind='barh', color=['#E6E6E6', '#F17CB0'])
    plt.title('传统课例 vs 策略改良课例：互动指标对比', fontsize=12)
    save_fig('C1_interaction_comparison', 'case_study')

    # 图 2: 课堂参与度随时间波动 (折线图)
    plt.figure(figsize=(8, 5))
    plt.plot(df_eng['时间(min)'], df_eng['传统教学'], 'o--', label='传统教学', color='gray')
    plt.plot(df_eng['时间(min)'], df_eng['策略改良'], 's-', label='策略改良', color='red')
    plt.fill_between(df_eng['时间(min)'], df_eng['传统教学'], df_eng['策略改良'], color='red', alpha=0.1)
    plt.title('课堂参与度实时变化趋势 (40min)', fontsize=12)
    plt.xlabel('时间 (分钟)')
    plt.ylabel('参与度百分比 (%)')
    plt.legend()
    save_fig('C2_engagement_trend', 'case_study')

    # 3. 访谈分析
    df_kw, attitudes = generate_interview_data()
    
    # 图 1: 访谈高频关键词 (条形图)
    plt.figure(figsize=(8, 5))
    df_kw.sort_values('提及频次', ascending=True).plot(kind='barh', x='关键词', y='提及频次', color='#60BD68', legend=False)
    plt.title('访谈关键词频次分析：对培养策略的反馈', fontsize=12)
    save_fig('I1_keyword_freq', 'interview')

    # 图 2: 不同群体对策略满意度分布 (散点图模拟分布)
    plt.figure(figsize=(7, 5))
    plt.scatter(['学生']*5, attitudes['学生(n=5)'], color='blue', label='学生')
    plt.scatter(['家长']*30, attitudes['家长(n=30)'], color='orange', alpha=0.5, label='家长')
    plt.axhline(y=4.5, color='red', linestyle='--', label='教师满意度')
    plt.ylim(0, 5)
    plt.ylabel('满意度评分 (0-5)')
    plt.legend()
    plt.title('不同群体对兴趣培养策略的满意度分布', fontsize=12)
    save_fig('I2_satisfaction_distribution', 'interview')

    # 保存 Excel 数据
    with pd.ExcelWriter('full_research_data.xlsx') as writer:
        df_q.to_excel(writer, sheet_name='问卷调查原始数据', index=False)
        df_cases.to_excel(writer, sheet_name='案例对比指标', index=False)
        df_kw.to_excel(writer, sheet_name='访谈词频统计', index=False)

    print("--- 综合分析完成 ---")
    print("数据文件: full_research_data.xlsx")
    print("所有图表已按类别保存在 analysis_results 文件夹中。")

if __name__ == "__main__":
    run_full_analysis()
