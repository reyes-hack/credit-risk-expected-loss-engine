"""Portfolio interface for the calibrated two-year credit-risk proxy."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.config import ExpectedLossAssumptions, ILLUSTRATIVE_ASSUMPTIONS
from src.predict import predict_records


LOW_RISK = {
    "utilization_pct": 5.0, "age": 55, "income": 7000.0, "debt_ratio": 0.2,
    "late_30": 0, "late_60": 0, "late_90": 0, "credit_lines": 8,
    "real_estate": 1, "dependents": 1, "missing_income": False,
    "missing_dependents": False,
}
HIGH_RISK = {
    "utilization_pct": 110.0, "age": 35, "income": 2500.0, "debt_ratio": 0.8,
    "late_30": 3, "late_60": 2, "late_90": 2, "credit_lines": 10,
    "real_estate": 0, "dependents": 2, "missing_income": False,
    "missing_dependents": False,
}


def load_example(example):
    for key, value in example.items():
        st.session_state[key] = value
    st.session_state.pop("prediction", None)
    st.session_state.pop("predicted_profile", None)


st.set_page_config(page_title="Credit Risk | Angel Espinoza Reyes", page_icon="📊", layout="wide")
for key, value in LOW_RISK.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.markdown(
    """
    <style>
    .stApp { background: #f5f8fd; color: #172b4d; }
    [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e4eaf3; }
    [data-testid="stMainBlockContainer"] { max-width: 1200px; padding-top: 2rem; }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-color: #e2eaf5; border-radius: 16px; background: #ffffff;
    }
    [data-testid="stMetric"] {
        background: #f4f8ff; border: 1px solid #e2ebfa;
        border-radius: 14px; padding: 1rem;
    }
    .hero {
        padding: 2rem 2.2rem; border: 1px solid #dce8f8; border-radius: 20px;
        background: linear-gradient(120deg, #ffffff 0%, #e8f2ff 100%);
        margin-bottom: 1rem;
    }
    .hero-label { color: #2563eb; font-size: .75rem; font-weight: 750;
        letter-spacing: .12em; text-transform: uppercase; }
    .hero-title { color: #12284a; font-size: 2.1rem; font-weight: 750;
        line-height: 1.15; margin: .55rem 0; }
    .hero-text { color: #46607f; font-size: 1.05rem; margin: 0 0 .8rem; }
    .hero-author { color: #536f91; font-size: .88rem; font-weight: 600; }
    @media (max-width: 600px) {
        .hero { padding: 1.3rem; }
        .hero-title { font-size: 1.65rem; }
    }
    </style>
    <div class="hero">
        <div class="hero-label">Credit Risk &amp; Expected Loss</div>
        <div class="hero-title">Entiende el riesgo, paso a paso.</div>
        <div class="hero-text">Explora una estimación de riesgo crediticio y su posible
        impacto con un ejemplo sencillo.</div>
        <div class="hero-author">Proyecto de  · Angel Espinoza Reyes</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "Los deciles se basan en PD in-sample de entrenamiento; las bandas son ilustrativas. "
    "El test de desarrollo no es ciego y se requiere validación externa."
)

with st.sidebar:
    st.header("Ajusta el escenario")
    st.caption("Estos valores solo se usan para calcular la pérdida esperada ilustrativa.")
    st.info("EAD y LGD son supuestos ilustrativos, no datos observados del dataset.")
    ead = st.number_input(
        "Exposición al incumplimiento · EAD", min_value=0.0,
        value=ILLUSTRATIVE_ASSUMPTIONS.ead, step=1000.0, format="%.2f", key="ead",
        help="Monto supuesto expuesto si ocurre el incumplimiento, en unidades monetarias.",
    )
    lgd_pct = st.slider(
        "Severidad de pérdida · LGD (%)", min_value=0, max_value=100,
        value=int(ILLUSTRATIVE_ASSUMPTIONS.lgd * 100), step=1, key="lgd_pct",
        help="Porcentaje supuesto de la exposición que no se recuperaría.",
    )
    assumptions = ExpectedLossAssumptions(ead=ead, lgd=lgd_pct / 100)
    st.markdown("**¿Cómo se calcula?**")
    st.caption("PD × EAD × LGD = pérdida esperada ilustrativa.")
    st.divider()
    st.caption("Creado por **Angel Espinoza Reyes** ")

st.subheader("1. Comienza con un perfil")
st.caption("Usa un ejemplo ficticio o completa los datos. No se requieren datos personales.")
first, second = st.columns(2)
with first:
    st.button("Cargar ejemplo: Cliente Bajo Riesgo", on_click=load_example, args=(LOW_RISK,), use_container_width=True)
with second:
    st.button("Cargar ejemplo: Cliente Alto Riesgo", on_click=load_example, args=(HIGH_RISK,), use_container_width=True)

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.markdown("#### Datos financieros")
        st.caption("Ingresos, deuda y uso de las líneas de crédito.")
        st.number_input(
            "Uso de crédito revolving (%)", min_value=0.0, step=1.0,
            key="utilization_pct",
            help="Saldo utilizado de tarjetas y líneas personales dividido entre sus límites. 100 % significa utilizar todo el límite.",
        )
        st.slider("Edad (años)", min_value=0, max_value=110, key="age", help="Edad del cliente en años.")
        st.checkbox("Ingreso mensual no disponible", key="missing_income")
        st.number_input(
            "Ingreso mensual", min_value=0.0, step=100.0, key="income",
            disabled=st.session_state["missing_income"], help="Ingreso mensual reportado, en unidades monetarias.",
        )
        st.number_input(
            "Relación deuda/ingreso (ratio)", min_value=0.0, step=0.1,
            key="debt_ratio", help="Pagos mensuales de deuda y otros gastos divididos entre ingreso bruto. 0,4 equivale a 40 %. Sin ingreso fiable, el dato es ambiguo.",
        )
        st.number_input(
            "Líneas de crédito y préstamos abiertos", min_value=0, step=1, key="credit_lines",
            help="Número de créditos, préstamos y líneas abiertos.",
        )
with right:
    with st.container(border=True):
        st.markdown("#### Historial y obligaciones")
        st.caption("Número de atrasos previos y otras obligaciones reportadas.")
        st.number_input("Atrasos previos de 30 a 59 días", min_value=0, step=1, key="late_30",
                        help="Número de ocasiones con atraso de 30 a 59 días sin haber llegado a uno mayor.")
        st.number_input("Atrasos previos de 60 a 89 días", min_value=0, step=1, key="late_60",
                        help="Número de ocasiones con atraso de 60 a 89 días sin haber llegado a uno mayor.")
        st.number_input("Atrasos previos de 90 días o más", min_value=0, step=1, key="late_90",
                        help="Número de ocasiones con 90 días de atraso o más.")
        st.number_input("Préstamos o líneas inmobiliarias", min_value=0, step=1, key="real_estate",
                        help="Número de hipotecas y líneas de crédito respaldadas por inmuebles.")
        st.checkbox("Número de dependientes no disponible", key="missing_dependents")
        st.number_input(
            "Número de dependientes", min_value=0, step=1,
            key="dependents", disabled=st.session_state["missing_dependents"],
            help="Personas a cargo, excluyendo al propio cliente.",
        )

profile = {
    "RevolvingUtilizationOfUnsecuredLines": st.session_state["utilization_pct"] / 100,
    "age": st.session_state["age"],
    "NumberOfTime30-59DaysPastDueNotWorse": st.session_state["late_30"],
    "DebtRatio": st.session_state["debt_ratio"],
    "MonthlyIncome": None if st.session_state["missing_income"] else st.session_state["income"],
    "NumberOfOpenCreditLinesAndLoans": st.session_state["credit_lines"],
    "NumberOfTimes90DaysLate": st.session_state["late_90"],
    "NumberRealEstateLoansOrLines": st.session_state["real_estate"],
    "NumberOfTime60-89DaysPastDueNotWorse": st.session_state["late_60"],
    "NumberOfDependents": None if st.session_state["missing_dependents"] else st.session_state["dependents"],
}

st.subheader("2. Calcula la estimación")
st.caption("Revisa los datos y pulsa el botón. Puedes modificar los supuestos financieros en la barra lateral.")
if st.button("Calcular PD y pérdida esperada", type="primary", use_container_width=True):
    try:
        prediction = predict_records(profile).iloc[0]
    except (OSError, ValueError) as exc:
        st.session_state.pop("prediction", None)
        st.error(f"No se pudo calcular la predicción: {exc}")
        st.info("Verifique el modelo y su referencia; consulte las instrucciones de ejecución en el README.")
    else:
        st.session_state["prediction"] = {
            "PD": float(prediction["PD"]),
            "decil_riesgo": int(prediction["decil_riesgo"]),
            "banda_riesgo": str(prediction["banda_riesgo"]),
            "advertencias": str(prediction["advertencias"]),
        }
        st.session_state["predicted_profile"] = profile.copy()

if "prediction" in st.session_state:
    if st.session_state.get("predicted_profile") != profile:
        st.info("El perfil cambió; pulse «Calcular PD y pérdida esperada» para actualizar los resultados.")
    else:
        result = st.session_state["prediction"]
        st.subheader("3. Resultado ilustrativo")
        pd_column, risk_column, el_column = st.columns(3)
        pd_column.metric("PD estimada a dos años", f"{result['PD']:.2%}")
        pd_column.caption("Probabilidad estimada del evento; no es una certeza.")
        risk_column.metric("Decil / banda de riesgo", f"{result['decil_riesgo']} / {result['banda_riesgo']}")
        risk_column.caption("Posición relativa en train; bandas solo ilustrativas.")
        el_column.metric("Pérdida esperada ilustrativa", f"{result['PD'] * assumptions.ead * assumptions.lgd:,.2f}")
        el_column.caption("Importe estimado bajo los supuestos elegidos.")
        st.caption(
            f"EL = {result['PD']:.4%} × {assumptions.ead:,.2f} × {assumptions.lgd:.0%}. "
            "EAD y LGD son supuestos ilustrativos en unidades monetarias."
        )
        if result["advertencias"] == "Sin advertencias":
            st.success("Sin advertencias del validador de entrada.")
        else:
            st.warning("Advertencias de entrada: " + result["advertencias"])

st.divider()
with st.expander("Glosario: ¿qué significa cada término?"):
    st.markdown(
        """
        - **PD (probabilidad de incumplimiento):** aquí estima la probabilidad de
          morosidad de **90 días o más en dos años**; es una aproximación y no un
          default regulatorio ni una probabilidad anual.
        - **EAD (exposición al incumplimiento):** monto supuesto que estaría expuesto
          si ocurre el evento. No está incluido en el dataset.
        - **LGD (severidad de pérdida):** proporción supuesta de la exposición que
          no se recuperaría. No está incluida en el dataset.
        - **EL (pérdida esperada):** resultado ilustrativo de **PD × EAD × LGD**;
          no es una pérdida observada.
        - **Decil de riesgo:** grupo del 1 al 10 según cortes fijos de PD calculados
          *in-sample* sobre entrenamiento. El 10 representa mayor riesgo relativo.
        - **Banda:** resumen ilustrativo del decil: Bajo 1–4, Medio 5–7,
          Alto 8–9 y Muy Alto 10. No es una regla de aprobación.
        - **Crédito revolving:** tarjetas y líneas personales reutilizables; el
          porcentaje indicado compara el saldo utilizado con el límite.
        - **Relación deuda/ingreso:** pagos mensuales de deuda y otros gastos frente
          al ingreso bruto mensual; sin ingreso fiable su interpretación es ambigua.
        - **Atrasos:** número de ocasiones en cada intervalo de días de mora.
          Los valores 96 y 98 se marcan como códigos inusuales sin asumir su significado.
        - **Percentil 99 (p99):** umbral descriptivo de entrenamiento; superarlo
          genera una advertencia, pero no demuestra que el dato sea incorrecto.
        - **Dato faltante:** valor no disponible; el pipeline lo imputa con una
          mediana aprendida en entrenamiento y conserva indicadores cuando corresponde.
        """
    )
st.caption("Credit Risk & Expected Loss · Angel Espinoza Reyes · Solo para fines de portafolio")
