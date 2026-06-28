import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
matplotlib.rcParams['axes.unicode_minus'] = False

data = pd.read_csv('data/questionnaire/questionnaire_data.csv')

fig1, ax1 = plt.subplots(figsize=(10, 6))

interest_scores = data['兴趣得分']
mean_score = interest_scores.mean()
std_score = interest_scores.std()

bins = np.arange(0, 14, 1)
counts, edges, patches = ax1.hist(interest_scores, bins=bins, edgecolor='black', 
                                   color='steelblue', alpha=0.7, align='left')

ax1.axvline(x=mean_score, color='red', linestyle='--', linewidth=2, 
            label=f'平均值 ({mean_score:.2f}±{std_score:.2f})')

ax1.set_xlabel('兴趣得分（分）', fontsize=12)
ax1.set_ylabel('人数', fontsize=12)
ax1.set_title('学生兴趣得分频数分布直方图', fontsize=14, fontweight='bold')
ax1.set_xticks(np.arange(0, 13, 1))
ax1.legend(loc='upper right', fontsize=10)
ax1.grid(axis='y', alpha=0.3)

for i, count in enumerate(counts):
    if count > 0:
        ax1.text(i, count + 1, str(int(count)), ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('figure1_interest_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"图1已保存 - 平均兴趣得分: {mean_score:.2f}")

fig2, (ax2_left, ax2_right) = plt.subplots(1, 2, figsize=(14, 6))

male_data = data[data['性别'] == '男']['兴趣得分']
female_data = data[data['性别'] == '女']['兴趣得分']

male_mean = male_data.mean()
female_mean = female_data.mean()
male_std = male_data.std()
female_std = female_data.std()

x_gender = np.array([0, 1])
means_gender = [male_mean, female_mean]
stds_gender = [male_std, female_std]
colors_gender = ['steelblue', 'indianred']

bars1 = ax2_left.bar(x_gender, means_gender, yerr=stds_gender, capsize=5, 
                      color=colors_gender, edgecolor='black', alpha=0.7)

ax2_left.set_xticks(x_gender)
ax2_left.set_xticklabels(['男生', '女生'], fontsize=12)
ax2_left.set_ylabel('兴趣得分', fontsize=12)
ax2_left.set_title('男女生兴趣得分整体对比', fontsize=12, fontweight='bold')
ax2_left.grid(axis='y', alpha=0.3)

for i, (bar, mean, std) in enumerate(zip(bars1, means_gender, stds_gender)):
    ax2_left.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.1, 
                  f'{mean:.2f}±{std:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

grades = ['三年级', '四年级', '五年级']
x_grade = np.arange(len(grades))
width = 0.35

male_grade_means = []
male_grade_stds = []
female_grade_means = []
female_grade_stds = []

for grade in grades:
    male_grade_data = data[(data['年级'] == grade) & (data['性别'] == '男')]['兴趣得分']
    female_grade_data = data[(data['年级'] == grade) & (data['性别'] == '女')]['兴趣得分']
    male_grade_means.append(male_grade_data.mean())
    male_grade_stds.append(male_grade_data.std())
    female_grade_means.append(female_grade_data.mean())
    female_grade_stds.append(female_grade_data.std())

bars_male = ax2_right.bar(x_grade - width/2, male_grade_means, width, yerr=male_grade_stds,
                            label='男生', color='steelblue', edgecolor='black', alpha=0.7, capsize=5)
bars_female = ax2_right.bar(x_grade + width/2, female_grade_means, width, yerr=female_grade_stds,
                              label='女生', color='indianred', edgecolor='black', alpha=0.7, capsize=5)

ax2_right.set_xticks(x_grade)
ax2_right.set_xticklabels(grades, fontsize=12)
ax2_right.set_ylabel('兴趣得分', fontsize=12)
ax2_right.set_title('各年级男女生兴趣得分对比', fontsize=12, fontweight='bold')
ax2_right.legend(loc='upper right', fontsize=10)
ax2_right.grid(axis='y', alpha=0.3)

for bar, mean, std in zip(bars_male, male_grade_means, male_grade_stds):
    ax2_right.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.3, 
                   f'{mean:.1f}±{std:.1f}', ha='center', va='bottom', fontsize=9)
for bar, mean, std in zip(bars_female, female_grade_means, female_grade_stds):
    ax2_right.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.3, 
                   f'{mean:.1f}±{std:.1f}', ha='center', va='bottom', fontsize=9)

fig2.suptitle('男女生兴趣得分对比分析', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figure2_gender_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("图2已保存")

high_interest = data[data['兴趣得分'] >= 8]
mid_interest = data[(data['兴趣得分'] >= 4) & (data['兴趣得分'] < 8)]
low_interest = data[data['兴趣得分'] < 4]

high_pct = (high_interest['Part2_Q1'] == 'A').sum() / len(high_interest) * 100
mid_pct = (mid_interest['Part2_Q1'] == 'A').sum() / len(mid_interest) * 100
low_pct = (low_interest['Part2_Q1'] == 'A').sum() / len(low_interest) * 100

fig3, ax3 = plt.subplots(figsize=(10, 6))

groups = ['高兴趣组\n(得分≥8)', '中兴趣组\n(4≤得分<8)', '低兴趣组\n(得分<4)']
percentages = [high_pct, mid_pct, low_pct]
colors = ['forestgreen', 'gold', 'coral']

bars3 = ax3.bar(groups, percentages, color=colors, edgecolor='black', alpha=0.7, width=0.5)

ax3.set_ylabel('选择"老师上课有趣"的比例 (%)', fontsize=12)
ax3.set_title('图3 不同兴趣组学生选择"老师上课有趣"的比例对比\n' + 
              '(Part2_Q1: 会使你对数学产生兴趣的因素)', fontsize=14, fontweight='bold')
ax3.set_ylim(0, 50)
ax3.grid(axis='y', alpha=0.3)

for bar, pct in zip(bars3, percentages):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
             f'{pct:.1f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('figure3_interest_group_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("图3已保存")
print(f"  高兴趣组: {high_pct:.1f}%")
print(f"  中兴趣组: {mid_pct:.1f}%")
print(f"  低兴趣组: {low_pct:.1f}%")
print("\n所有图表绘制完成！")
