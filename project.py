# data_analysis.py
import glob
import os
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"   # 윈도우 기준
plt.rcParams["axes.unicode_minus"] = False

#년도
year_folders = ["23년", "24년"]

df_list = []

for year_folder in year_folders:
    pattern = os.path.join(year_folder, "*.xlsx")   # 파일 읽기
    files = glob.glob(pattern)

    if not files:
        print(f"{year_folder} 폴더에서 파일을 찾을 수 없음.")
        continue

    for f in files:
        print(f"파일 읽는 중 ({year_folder}):", f)
        temp = pd.read_excel(f)

        # 연도 컬럼 추가
        try:
            year_num = int(year_folder.replace("년", ""))  
            temp["연도"] = 2000 + year_num
        except:
            temp["연도"] = None

        df_list.append(temp)

if not df_list:
    raise FileNotFoundError("파일을 찾을 수 없음.")

# 모든 연도 데이터를 하나의 데이터프레임으로 통합
df = pd.concat(df_list, ignore_index=True)

print("\n=== 원본 전체 데이터 크기(23+24년) ===")
print(df.shape)
print(df[["연도", "발생년월"]].head())

#column 설정
need_cols = [
    "주야",
    "시군구",
    "기상상태",
    "노면상태",
    "도로형태",
    "사망자수",
    "중상자수",
    "경상자수",
    "부상신고자수",
]
df = df.dropna(subset=need_cols)

for col in ["사망자수", "중상자수", "경상자수", "부상신고자수"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

df["총사상자수"] = (
    df["사망자수"]
    + df["중상자수"]
    + df["경상자수"]
    + df["부상신고자수"]
)

#도로형태 대분류
df["도로형태대분류"] = df["도로형태"].astype(str).str.split(" - ").str[0]

#주야 (주간=0, 야간=1)
df["주야_원본"] = df["주야"]
df["주야"] = df["주야"].map({"주간": 0, "야간": 1})

#기상상태
df["기상상태_정제"] = df["기상상태"].replace({
    "맑음": "맑음",
    "흐림": "흐림",
    "비": "비",
    "눈": "눈",
    "눈/비": "비",
    "안개": "악천후",
    "강풍": "악천후",
    "태풍": "악천후",
    "황사": "악천후",
    "기타": "기타",
})

#노면상태
df["노면상태_정제"] = df["노면상태"].replace({
    "건조": "건조",
    "서리/결빙": "결빙",
    "결빙": "결빙",
    "적설": "적설",
    "젖음": "젖음",
    "습기": "젖음",
    "젖음/습기": "젖음",
    "침수": "악조건",
    "기타": "기타",
})

#시군구 → 시도
df["시도"] = df["시군구"].astype(str).str.split().str[0]

#데이터 저장
df.to_excel("accidents_processed_23_24.xlsx", index=False)
print("\naccidents_processed_23_24.xlsx 로 데이터 저장 완료")


group_weather = (
    df.groupby("기상상태_정제")
    .size()
    .reset_index(name="사고건수")
)
group_weather.to_excel("group_기상상태.xlsx", index=False)

group_type_law = df.groupby(["사고유형", "법규위반"]).size().unstack(fill_value=0)
group_type_law.to_excel("group_사고유형_법규위반.xlsx")

group_road = (
    df.groupby("도로형태대분류")[["사망자수", "중상자수", "경상자수"]]
    .sum()
)
group_road.to_excel("group_도로형태_대분류.xlsx")

death_table = (
    df.groupby("시군구")["사망자수"]
    .sum()
    .sort_values(ascending=False)
)
death_table.to_excel("시군구별_사망자수_표.xlsx")

print("\n=== 결과 일부 출력 ===")
print("\n기상상태별 사고건수:")
print(group_weather)
print("\n도로형태 대분류별 사상자수:")
print(group_road.head())
print("\n시군구별 사망자수 상위 5개:")
print(death_table.head())

#시도별 사상자율

accidents_by_sido = df.groupby("시도").size().rename("사고건수")
casualty_by_sido = df.groupby("시도")["총사상자수"].sum().rename("총사상자수")

sido_stats = pd.concat([accidents_by_sido, casualty_by_sido], axis=1)
sido_stats["사상자율"] = sido_stats["총사상자수"] / sido_stats["사고건수"]
sido_stats = sido_stats.sort_values("사상자율", ascending=False)
sido_stats.to_excel("시도별_사상자율.xlsx")

plt.figure(figsize=(10, max(6, len(sido_stats) * 0.4)))
y = range(len(sido_stats))
plt.barh(y, sido_stats["사상자율"], color="darkorange")
plt.yticks(y, sido_stats.index, fontsize=10)
plt.xlabel("사상자율 (총사상자수 ÷ 사고건수)")
plt.ylabel("시·도")
plt.title("시·도별 교통사고 사상자율(23+24년)")
plt.tight_layout()
plt.show()

#기상상태별 사상자율

acc_weather = df.groupby("기상상태_정제").size().rename("사고건수")
casual_weather = df.groupby("기상상태_정제")["총사상자수"].sum().rename("총사상자수")

weather_stats = pd.concat([acc_weather, casual_weather], axis=1)
weather_stats["사상자율"] = weather_stats["총사상자수"] / weather_stats["사고건수"]
weather_stats = weather_stats.sort_values("사상자율", ascending=False)
weather_stats.to_excel("기상상태별_사상자율.xlsx")

plt.figure(figsize=(8, 6))
plt.bar(weather_stats.index, weather_stats["사상자율"], color="steelblue")
plt.xlabel("기상상태(정제)")
plt.ylabel("사상자율 (총사상자수 ÷ 사고건수)")
plt.title("기상상태별 사상자율(23+24년)")
plt.tight_layout()
plt.show()

#도로형태별 사상자율

acc_road2 = df.groupby("도로형태대분류").size().rename("사고건수")
casual_road2 = df.groupby("도로형태대분류")["총사상자수"].sum().rename("총사상자수")

road_stats = pd.concat([acc_road2, casual_road2], axis=1)
road_stats["사상자율"] = road_stats["총사상자수"] / road_stats["사고건수"]
road_stats = road_stats.sort_values("사상자율", ascending=False)
road_stats.to_excel("도로형태별_사상자율.xlsx")

plt.figure(figsize=(8, 6))
plt.bar(road_stats.index, road_stats["사상자율"], color="darkred")
plt.xlabel("도로형태 대분류")
plt.ylabel("사상자율 (총사상자수 ÷ 사고건수)")
plt.title("도로형태(대분류)별 사상자율(23+24년)")
plt.tight_layout()
plt.show()

print("\n프로그램 종료.")
