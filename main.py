import streamlit as st
import pandas as pd
import numpy as np
import io

# 데이터 파일 이름
DATA_FILENAME = "광주광역시_서부소방서 관내 화재발생 현황_20241231.csv"

def load_data():
    """CSV 파일을 로드하고 분석에 맞게 데이터를 정리합니다."""
    try:
        # 파일 인코딩 문제 해결을 위해 'cp949'와 'utf-8' 시도
        try:
            df = pd.read_csv(DATA_FILENAME, encoding='cp949')
        except UnicodeDecodeError:
            df = pd.read_csv(DATA_FILENAME, encoding='utf-8')

        st.success(f"데이터 파일 **{DATA_FILENAME}** 로드 완료.")
        
        # '구분'을 인덱스로 설정하고 필요한 연도 열만 선택
        df_processed = df.set_index('구분')[['2019년', '2020년', '2021년', '2022년', '2023년', '2024년']]
        
        # 데이터프레임의 행과 열을 전환 (T: Transpose)
        # 이제 각 행은 연도가 되고, 각 열은 '화재건수', '사망', '부상', '재산피해(천원)' 등의 속성이 됨
        df_transposed = df_processed.T
        
        # 데이터 타입 확인 및 숫자로 변환 (NaN은 0으로 임시 처리 후, 분석에서 제외되므로 큰 문제 없음)
        for col in df_transposed.columns:
            # 쉼표 제거 (재산피해 등에서 발생 가능)
            df_transposed[col] = df_transposed[col].astype(str).str.replace(',', '').replace('-', '0')
            df_transposed[col] = pd.to_numeric(df_transposed[col], errors='coerce').fillna(0) # 숫자로 변환, 오류는 NaN 처리 후 0으로 채움

        return df_transposed

    except FileNotFoundError:
        st.error(f"오류: 데이터 파일 **{DATA_FILENAME}**을 찾을 수 없습니다. 파일이 `app.py`와 같은 폴더에 있는지 확인해주세요.")
        return None
    except Exception as e:
        st.error(f"데이터 로드 및 처리 중 오류가 발생했습니다: {e}")
        return None

def analyze_correlation(df):
    """데이터프레임의 속성 간 상관관계를 분석합니다."""
    
    # 피어슨 상관계수 행렬 계산
    # .corr() 메서드는 각 속성(열) 간의 상관계수를 계산합니다.
    correlation_matrix = df.corr()
    
    # 1. 자기 자신과의 상관관계 (항상 1)를 제외하기 위해 마스크 생성
    # np.triu는 상삼각 행렬을 반환하며, k=1은 대각선 바로 위부터 시작하도록 합니다.
    upper = correlation_matrix.where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))
    
    # 2. 상관계수와 속성 쌍 추출
    # stack()을 사용하여 DataFrame을 Series로 변환
    correlations = upper.stack().sort_values(ascending=False)
    
    return correlations, correlation_matrix

def display_correlation_result(title, result):
    """상관관계 분석 결과를 표시합니다."""
    st.subheader(title)
    
    if not result.empty:
        # 가장 높은/낮은 상관계수 쌍
        pair = result.index[0]
        value = result.iloc[0]
        
        st.info(f"**속성 쌍:** **{pair[0]}**와(과) **{pair[1]}**")
        st.success(f"**상관계수:** **{value:.4f}**")
        
        # 상관계수에 따른 해석
        if value > 0.8:
            interpretation = "매우 강한 양의 상관관계"
        elif value > 0.6:
            interpretation = "강한 양의 상관관계"
        elif value < -0.8:
            interpretation = "매우 강한 음의 상관관계"
        elif value < -0.6:
            interpretation = "강한 음의 상관관계"
        else:
            interpretation = "보통 수준의 상관관계"
            
        st.markdown(f"> **해석:** 이 두 속성은 **{interpretation}**를 보입니다.")
    else:
        st.warning("분석할 수 있는 상관관계 데이터가 부족합니다.")

def main():
    """Streamlit 메인 함수"""
    st.set_page_config(page_title="화재현황 데이터 상관관계 분석", layout="wide")
    
    st.title("🔥 광주광역시 서부소방서 관내 화재현황 데이터 분석")
    st.markdown("---")

    df_transposed = load_data()

    if df_transposed is not None:
        st.header("🔍 연도별 데이터 개요")
        st.dataframe(df_transposed, use_container_width=True)

        st.header("📊 속성 간 상관관계 분석")
        
        # 상관관계 분석 실행
        correlations, correlation_matrix = analyze_correlation(df_transposed)
        
        # 가장 높은 양의 상관관계
        most_positive_corr = correlations.head(1)
        # 가장 높은 음의 상관관계 (가장 작은 값)
        most_negative_corr = correlations.tail(1).sort_values(ascending=True)

        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("⏫ 가장 높은 양의 상관관계 확인", use_container_width=True):
                display_correlation_result("가장 높은 **양의 상관관계**", most_positive_corr)
        
        with col2:
            if st.button("⏬ 가장 높은 음의 상관관계 확인", use_container_width=True):
                display_correlation_result("가장 높은 **음의 상관관계**", most_negative_corr)

        st.markdown("---")
        
        # 전체 상관계수 행렬 시각화
        st.subheader("전체 상관계수 행렬 (히트맵)")
        st.dataframe(correlation_matrix.style.background_gradient(cmap='coolwarm', axis=None).format(precision=4), use_container_width=True)
        
        # 주의사항
        st.caption("참고: 이 분석은 연도(2019년~2024년)를 데이터 포인트로 사용하여 '화재건수', '사망', '부상', '재산피해' 등의 속성 간의 추세 유사성을 분석한 것입니다. 데이터 수가 적어(6개 연도) 해석에 주의가 필요합니다.")

if __name__ == "__main__":
    main()
