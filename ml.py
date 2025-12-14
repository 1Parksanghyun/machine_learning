# ml_knn.py  : 사고 발생 후 '위험도 등급' 예측 KNN 모델

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_excel("accidents_processed_23_24.xlsx")
print("불러온 데이터 크기:", df.shape)

# 2. 위험도 등급
def severity_row(row):
    if row["사망자수"] >= 1:
        return 3
    elif row["중상자수"] >= 1:
        return 2
    elif row["경상자수"] >= 1:
        return 1
    else:
        return 0

df["위험등급"] = df.apply(severity_row, axis=1)

print("\n위험등급 분포(0=경미,1=경상,2=중상,3=사망):")
print(df["위험등급"].value_counts().sort_index())

# 3. 입력 특징 선택
feature_cols = ["주야", "기상상태_정제", "노면상태_정제",
                "도로형태대분류", "시도", "연도"]

X_cat = df[feature_cols].copy()

# 4. 범주형 변수 원-핫 인코딩
X = pd.get_dummies(X_cat)
y = df["위험등급"]

print("\n입력 특징 차원:", X.shape)

# 5. train/test 분할 (등급 비율 유지 stratify)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

knn = KNeighborsClassifier(n_neighbors=5, metric="manhattan")
knn.fit(X_train, y_train)

# 7. 예측
y_pred = knn.predict(X_test)

# 8. 평가
print("\n=== KNN 사고 위험등급 예측 모델 평가 (0=경미,3=사망) ===")
print("정확도(Accuracy):", accuracy_score(y_test, y_pred))

label_names = ["경미사고", "경상사고", "중상사고", "사망사고"]
labels = [0, 1, 2, 3]

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=labels,            # 등급 0~3 강제 지정
    target_names=label_names,
    zero_division=0           # 어떤 등급을 하나도 예측 못 해도 0으로 처리
))

print("\nConfusion Matrix (행=실제, 열=예측):")
print(confusion_matrix(y_test, y_pred, labels=labels))


# === 9. 테스트 데이터에서 실제 vs 예측 비교해 보기 ===

label_names = {0: "경미사고", 1: "경상사고", 2: "중상사고", 3: "사망사고"}

# y_test와 y_pred를 하나의 표로 묶기
compare_df = pd.DataFrame({
    "실제위험등급": y_test,
    "예측위험등급": y_pred
}, index=y_test.index)

# 한글 라벨 컬럼도 추가
compare_df["실제(라벨)"] = compare_df["실제위험등급"].map(label_names)
compare_df["예측(라벨)"] = compare_df["예측위험등급"].map(label_names)
compare_df["정답여부"] = compare_df["실제위험등급"] == compare_df["예측위험등급"]

print("\n=== 테스트 데이터 중 일부 (실제 vs 예측) ===")
print(compare_df.head(20))   # 앞에서 20개 정도만 확인

cols_show = ["연도", "시도", "주야_원본", "기상상태_정제",
             "노면상태_정제", "도로형태대분류", "위험등급"]

sample_idx = compare_df.sample(10, random_state=0).index  # 테스트 데이터 중 랜덤 10개

print("\n=== 랜덤 10건: 조건 + 실제위험등급 + 예측위험등급 ===")
result_view = df.loc[sample_idx, cols_show].copy()
result_view["위험등급(라벨)"] = result_view["위험등급"].map(label_names)
result_view["예측위험등급"] = compare_df.loc[sample_idx, "예측위험등급"] 
result_view["예측(라벨)"] = result_view["예측위험등급"].map(label_names)

print(result_view)

print("\n실행 완료")