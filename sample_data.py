import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.plot import plot_plotly
import plotly.offline as py

# 1. 가상의 시계열 샘플 데이터 생성 함수
@st.cache_data
def generate_sample_data():
    # 2023년 1월 1일부터 100일치의 가상 날짜 생성
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    # 우상향 추세 + 약간의 노이즈(랜덤값)가 섞인 가상의 수요 데이터 생성
    values = np.linspace(10, 50, 100) + np.random.normal(0, 5, 100)
    
    df = pd.DataFrame({'Date': dates, 'Value': values})
    return df

st.title("📈 자동화된 시계열 예측 대시보드")

# 2. 사이드바에 파일 업로더 및 파라미터(시평) 설정 UI 구성
st.sidebar.header("설정 (Settings)")
uploaded_file = st.sidebar.file_uploader("단변량 시계열 CSV 파일을 업로드하세요", type=['csv'])

# 과제 요구사항인 '시평(예측 기간)' 파라미터 조절용 슬라이더
forecast_horizon = st.sidebar.slider("예측 기간 (시평) 설정", min_value=7, max_value=365, value=30)

# 3. 데이터 로드 로직 (업로드 유무에 따른 분기)
if uploaded_file is not None:
    st.success("파일이 성공적으로 업로드되었습니다!")
    df = pd.read_csv(uploaded_file)
else:
    st.info("업로드된 파일이 없어 기본 샘플 데이터를 사용합니다.")
    df = generate_sample_data()

# 4. 데이터 확인용 테이블 및 기본 그래프 출력
st.subheader("데이터 미리보기")
st.write(df.head())

st.subheader("현재 데이터 추세")
# Date 컬럼을 인덱스로 설정해야 선 그래프가 시간순으로 예쁘게 그려집니다.
chart_data = df.set_index(df.columns[0]) 
st.line_chart(chart_data)

st.markdown("---")
st.subheader("🔮 시계열 자동 예측 및 성능 평가")

# 1. Prophet 모델이 인식할 수 있도록 변수명 변경 (날짜=ds, 값=y)
prophet_df = df.rename(columns={df.columns[0]: 'ds', df.columns[1]: 'y'})

with st.spinner('AI가 패턴을 학습하고 미래를 예측하고 있습니다...'):
    # 2. 모델 생성 및 학습
    model = Prophet()
    model.fit(prophet_df)
    
    # 3. 미래 예측 (forecast_horizon은 사이드바의 슬라이더 값과 연동됨)
    future = model.make_future_dataframe(periods=forecast_horizon)
    forecast = model.predict(future)
    
    # 4. 평가 지표 계산 (과제 요구사항 반영 - 요약 노트 기준)
    # 실제 데이터가 있는 구간까지만 오차를 계산합니다.
    actual = prophet_df['y']
    predicted = forecast.loc[:len(actual)-1, 'yhat']
    
    mse = np.mean((actual - predicted)**2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(actual - predicted))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    
    # 5. 평가지표를 화면 상단에 예쁘게 패널 형태로 출력
    st.write("📊 **모델 예측 성능 평가 (오차가 작을수록 좋습니다)**")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MSE (평균제곱오차)", f"{mse:.2f}")
    col2.metric("RMSE (평균오차)", f"{rmse:.2f}")
    col3.metric("MAE (절대오차)", f"{mae:.2f}")
    col4.metric("MAPE (퍼센트오차)", f"{mape:.2f}%")
    
    st.markdown("<br>", unsafe_allow_html=True) # 줄바꿈
    
    # 6. 미래 예측 결과 인터랙티브 시각화 (마우스 반응형)
    st.write(f"📈 **향후 {forecast_horizon}일 예측 그래프** (파란색 선이 예측값입니다)")
    fig = plot_plotly(model, forecast)
    st.plotly_chart(fig, use_container_width=True)