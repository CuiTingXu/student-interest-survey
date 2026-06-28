import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from scipy import stats

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei'] # Windows系统使用黑体
plt.rcParams['axes.unicode_minus'] = False

def generate_mock_data(n=200):
    # 1. 基础信息生成
    grades = ['三年级', '四年级', '五年级']
    genders = ['男', '女']
    levels = ['优秀', '良好', '中等', '合格'] # 对应 A, B, C, D
    
    data = []
    for _ in range(n):
        grade = random.choice(grades)
        gender = random.choice(genders)
        # 根据学业水平设置兴趣的基础倾向
        level = random.choices(levels, weights=[0.25, 0.4, 0.2, 0.15])[0]
        
        # 2. 第一部分：12道判断题 (1:√, 0:×)
        # 兴趣得分倾向：优秀生得分概率高，学困生得分概率低
        prob_true = 0.8 if level == '优秀' else 0.6 if level == '良好' else 0.4
        
        part1_scores = []
        for i in range(1, 13):
            # Q4, Q8 是反向计分 (符合情况选×计1分)
            if i in [4, 8]:
                # 对于负向题目，高兴趣学生倾向于选 × (即不符合)
                # 随机生成是否选 √ (符合)
                val = 1 if random.random() > prob_true else 0 # 1表示选√，0表示选×
            else:
                # 对于正向题目，高兴趣学生倾向于选 √ (即符合)
                val = 1 if random.random() < prob_true else 0
            part1_scores.append(val)
        
        # 3. 第二部分：14道选择题 (模拟选项分布)
        part2_answers = []
        # Q1-Q14 的选项范围
        options = {
            1: ['A', 'B', 'C', 'D'], # 多选，这里简化为存字符串如 "A,B"
            2: ['A', 'B', 'C', 'D'], # 多选
            3: ['A', 'B', 'C', 'D'],
            4: ['A', 'B', 'C', 'D'], # 多选
            5: ['A', 'B', 'C', 'D'],
            6: ['A', 'B', 'C', 'D'],
            7: ['A', 'B', 'C', 'D'],
            8: ['A', 'B', 'C', 'D'],
            9: ['A', 'B', 'C', 'D'],
            10: ['A', 'B', 'C'],
            11: ['A', 'B', 'C', 'D'],
            12: ['A', 'B', 'C'],
            13: ['A', 'B', 'C'],
            14: ['A', 'B', 'C', 'D']
        }
        
        for i in range(1, 15):
            if i in [1, 2, 4]: # 多选题模拟
                ans = "".join(sorted(random.sample(options[i], k=random.randint(1, 2))))
            else:
                # 根据兴趣水平影响部分选项
                if i == 5: # 带着问题学习，优秀生倾向选 A/B
                    ans = random.choices(['A', 'B', 'C', 'D'], weights=[0.4, 0.4, 0.1, 0.1])[0] if level == '优秀' else random.choice(['C', 'D'])
                else:
                    ans = random.choice(options[i])
            part2_answers.append(ans)
            
        row = [grade, gender, level] + part1_scores + part2_answers
        data.append(row)
    
    # 定义列名
    cols = ['年级', '性别', '学业水平'] + [f'P1_Q{i}' for i in range(1, 13)] + [f'P2_Q{i}' for i in range(1, 15)]
    df = pd.DataFrame(data, columns=cols)
    
    # 4. 计分逻辑
    score_df = df.copy()
    for i in range(1, 13):
        col = f'P1_Q{i}'
        if i in [4, 8]:
            score_df[col] = score_df[col].apply(lambda x: 1 if x == 0 else 0)
    
    df['兴趣总分_前测'] = score_df[[f'P1_Q{i}' for i in range(1, 13)]].sum(axis=1)
    
    # 5. 模拟后测数据 (实施一个月策略后的提升)
    # 策略：生活化情境、小组合作、激励评价
    # 模拟提升：平均提升 1.5 - 2.5 分，且标准差缩小
    df['兴趣总分_后测'] = df['兴趣总分_前测'].apply(lambda x: min(12, x + random.uniform(1.0, 3.0) if x < 10 else min(12, x + random.uniform(0.5, 1.5))))
    
    return df

def analyze_and_plot(df):
    print("--- 实验前后测对比统计 ---")
    pre_mean = df['兴趣总分_前测'].mean()
    post_mean = df['兴趣总分_后测'].mean()
    print(f"前测均值: {pre_mean:.2f}")
    print(f"后测均值: {post_mean:.2f}")
    
    t_stat, p_val = stats.ttest_rel(df['兴趣总分_前测'], df['兴趣总分_后测'])
    print(f"配对样本t检验: t={t_stat:.3f}, p={p_val:.4f}")
    
    # 创建图表目录
    import os
    if not os.path.exists('analysis_results'):
        os.makedirs('analysis_results')
    
    # 绘图 1: 前后测对比条形图
    plt.figure(figsize=(8, 6))
    plt.bar(['前测', '后测'], [pre_mean, post_mean], color=['lightgray', 'skyblue'])
    plt.title('数学学习兴趣培养策略实施前后对比', fontsize=15)
    plt.ylabel('平均分')
    plt.ylim(0, 12)
    for i, v in enumerate([pre_mean, post_mean]):
        plt.text(i, v + 0.2, f"{v:.2f}", ha='center', fontweight='bold')
    plt.savefig('analysis_results/pre_post_comparison.png')

    # 绘图 2: 不同年级前测分布
    plt.figure(figsize=(10, 6))
    df.boxplot(column='兴趣总分_前测', by='年级', grid=False)
    plt.title('各年级学生数学兴趣原始水平(前测)', fontsize=15)
    plt.suptitle('')
    plt.savefig('analysis_results/grade_interest_pre.png')
    
    # 绘图 3: 不同学业水平兴趣对比 (条形图)
    plt.figure(figsize=(10, 6))
    level_means = df.groupby('学业水平')['兴趣总分_前测'].mean().reindex(['优秀', '良好', '中等', '合格'])
    level_means.plot(kind='bar', color=['skyblue', 'lightgreen', 'orange', 'salmon'])
    plt.title('不同学业水平学生的平均数学兴趣得分(前测)', fontsize=15)
    plt.ylabel('平均得分')
    plt.xticks(rotation=0)
    plt.savefig('analysis_results/level_interest.png')
    
    # 绘图 4: 第二部分 Q6 教师常用教学方式分布 (饼图)
    plt.figure(figsize=(8, 8))
    q6_counts = df['P2_Q6'].value_counts().sort_index()
    # 假设 A, B, C, D 对应
    labels = ['讲授法', '讨论法', '指导练习法', '发现法']
    # 过滤掉不存在的选项以防报错
    q6_data = [q6_counts.get(l, 0) for l in ['A', 'B', 'C', 'D']]
    plt.pie(q6_data, labels=labels, autopct='%1.1f%%', startangle=140)
    plt.title('学生感知的教师常用教学方式分布 (Q6)', fontsize=15)
    plt.savefig('analysis_results/teaching_methods.png')

    # 保存原始数据到 Excel
    df.to_excel('survey_data_mock.xlsx', index=False)
    print("\n数据已保存至 survey_data_mock.xlsx")
    print("分析图表已保存至 analysis_results/ 文件夹")

if __name__ == "__main__":
    df = generate_mock_data(200)
    analyze_and_plot(df)
