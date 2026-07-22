import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import datetime

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Chess Winner Prediction",
    page_icon="♟️",
    layout="wide"
)


# ==========================================
# Gauge Function  ← ADD IT HERE
# ==========================================

def confidence_gauge(confidence):

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence,
        title={"text":"Prediction Confidence"},
        number={"suffix":"%"},
        gauge={
            "axis":{"range":[0,100]},
            "bar":{"color":"#2563EB"},
            "steps":[
                {"range":[0,50],"color":"#EF4444"},
                {"range":[50,75],"color":"#FACC15"},
                {"range":[75,100],"color":"#22C55E"},
            ]
        }
    ))

    fig.update_layout(height=350)

    return fig
# ==========================================
# Load Models
# ==========================================

try:

    model = joblib.load(
        "models/chess_xgboost_model.pkl"
    )

    winner_encoder = joblib.load(
        "models/winner_encoder.pkl"
    )

    victory_encoder = joblib.load(
        "models/victory_encoder.pkl"
    )

    increment_encoder = joblib.load(
        "models/increment_encoder.pkl"
    )

    eco_encoder = joblib.load(
        "models/eco_encoder.pkl"
    )

    opening_encoder = joblib.load(
        "models/opening_encoder.pkl"
    )


except Exception as e:

    st.error(
        f"Error loading model files: {e}"
    )

    st.stop()



# ==========================================
# Banner
# ==========================================

try:

    st.image(
        "assets/chess_banner.png",
        use_container_width=True
    )

except:

    pass



# ==========================================
# Chess AI Custom CSS
# ==========================================

st.markdown("""
<style>


/* Main Background */

.stApp{

background:
linear-gradient(
135deg,
#08111f,
#102542,
#08111f
);

}


/* Floating Chess */

.chess-bg{

position:fixed;
top:0;
left:0;
width:100%;
height:100%;
pointer-events:none;
z-index:0;

}


.chess-bg span{

position:absolute;
color:rgba(255,255,255,0.08);
font-size:60px;
animation:float 20s linear infinite;

}


.chess-bg span:nth-child(1){
left:5%;
}

.chess-bg span:nth-child(2){
left:20%;
}

.chess-bg span:nth-child(3){
left:35%;
}

.chess-bg span:nth-child(4){
left:50%;
}

.chess-bg span:nth-child(5){
left:65%;
}

.chess-bg span:nth-child(6){
left:80%;
}

.chess-bg span:nth-child(7){
left:90%;
}



@keyframes float{

0%{

transform:translateY(100vh);

opacity:0;

}


50%{

opacity:0.3;

}


100%{

transform:translateY(-120vh);

opacity:0;

}

}



/* Title */

.big-title{

font-size:48px;

font-weight:900;

color:#FFD700;

text-align:center;

text-shadow:
0 0 15px #FFD700;

}



/* Cards */

.card{

background:
rgba(30,58,138,0.85);

color:white;

border-radius:20px;

padding:25px;

text-align:center;

box-shadow:
0 0 25px rgba(0,0,0,0.5);

}



/* Sidebar */

[data-testid="stSidebar"]{

background:
linear-gradient(
180deg,
#050A18,
#0B1D3A,
#102A43
)!important;

border-right:
3px solid #FFD700;

}

/* ==========================================
   Sidebar Labels
========================================== */

[data-testid="stSidebar"] label{
    color:white !important;
    font-size:18px;
    font-weight:600;
}

/* ==========================================
   Selectbox Container
========================================== */

[data-testid="stSidebar"] [data-baseweb="select"]{
    background:white !important;
    border:2px solid #FFD700 !important;
    border-radius:12px !important;
}

/* ==========================================
   Selected Text (True / False / Draw / Mate)
========================================== */

[data-testid="stSidebar"] [data-baseweb="select"] p,
[data-testid="stSidebar"] [data-baseweb="select"] span,
[data-testid="stSidebar"] [data-baseweb="select"] div{
    color:#001F54 !important;
    -webkit-text-fill-color:#001F54 !important;
    font-weight:bold !important;
}

/* ==========================================
   Dropdown Menu
========================================== */

div[role="listbox"]{
    background:white !important;
}

/* ==========================================
   Dropdown Options
========================================== */

div[role="option"]{
    color:#001F54 !important;
    background:white !important;
    font-weight:bold;
}

div[role="option"]:hover{
    background:#FFD700 !important;
    color:black !important;
}

/* ==========================================
   Dropdown Arrow
========================================== */

[data-testid="stSidebar"] svg{
    fill:#001F54 !important;
}



/* Sidebar Heading */

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3{

color:#FFD700!important;

font-weight:900;

}



/* Sidebar Inputs */

[data-testid="stSidebar"] input{

background:white!important;

color:#001F54!important;

-webkit-text-fill-color:#001F54!important;

border:

2px solid #FFD700!important;

border-radius:12px!important;

}



/* Select Box */

[data-testid="stSidebar"] [data-baseweb="select"] {
    background: white !important;
    border: 2px solid #FFD700 !important;
    border-radius: 12px !important;
}

/* Selected value (True / False) */

[data-testid="stSidebar"] [data-baseweb="select"] div {
    color: #001F54 !important;
    -webkit-text-fill-color: #001F54 !important;
    font-weight: bold !important;
}

/* All text inside selectbox */

[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #001F54 !important;
    -webkit-text-fill-color: #001F54 !important;
}

/* Dropdown menu */

[role="listbox"] {
    background: white !important;
}

/* Dropdown options */

[role="option"] {
    color: #001F54 !important;
    background: white !important;
}

[role="option"]:hover {
    background: #FFD700 !important;
    color: black !important;
}

/* ==========================
   Predict Button
========================== */

.stButton > button {

    width:100%;
    height:60px;

    border:none;
    border-radius:18px;

    background:linear-gradient(
        135deg,
        #FFD700,
        #FFA500
    );

    color:#111827;

    font-size:20px;
    font-weight:700;

    letter-spacing:0.5px;

    cursor:pointer;

    transition:all 0.35s ease;

    box-shadow:0 10px 25px rgba(255,165,0,0.35);

}


/* Hover Effect */

.stButton > button:hover{

    transform:translateY(-3px) scale(1.03);

    box-shadow:
        0 0 15px #FFD700,
        0 0 30px #FFA500;

    background:linear-gradient(
        135deg,
        #FFE44D,
        #FFB300
    );

}


/* Click Effect */

.stButton > button:active{

    transform:scale(0.98);

}


/* Keyboard Focus */

.stButton > button:focus{

    outline:none;

    box-shadow:
        0 0 0 3px rgba(255,215,0,0.35);

}

/* Metrics */

[data-testid="stMetric"]{

background:
rgba(255,255,255,0.1);

padding:15px;

border-radius:15px;

}


</style>
""",
unsafe_allow_html=True)



# ==========================================
# Animated Background
# ==========================================

st.markdown(
"""
<div class="chess-bg">

<span>&#9812;</span>
<span>&#9813;</span>
<span>&#9814;</span>
<span>&#9815;</span>
<span>&#9816;</span>
<span>&#9817;</span>
<span>&#9818;</span>

</div>
""",
unsafe_allow_html=True
)



# ==========================================
# Sidebar
# ==========================================

st.sidebar.title("♟️ Game Settings")


rated = st.sidebar.selectbox(
    "Rated Game",
    [True, False]
)


turns = st.sidebar.number_input(
    "Number of Turns",
    min_value=1,
    max_value=300,
    value=40
)


victory_status = st.sidebar.selectbox(
    "Victory Status",
    victory_encoder.classes_
)


increment_code = st.sidebar.selectbox(
    "Increment Code",
    increment_encoder.classes_
)


white_rating = st.sidebar.number_input(
    "White Rating",
    min_value=100,
    max_value=3000,
    value=1500
)


black_rating = st.sidebar.number_input(
    "Black Rating",
    min_value=100,
    max_value=3000,
    value=1500
)


opening_eco = st.sidebar.selectbox(
    "Opening ECO",
    eco_encoder.classes_
)


opening_name = st.sidebar.selectbox(
    "Opening Name",
    opening_encoder.classes_
)


opening_ply = st.sidebar.number_input(
    "Opening Ply",
    min_value=1,
    max_value=50,
    value=5
)

# ==========================================
# Main Dashboard Header
# ==========================================

st.markdown(
"""
<div class="big-title">

&#9817; Chess AI Winner Predictor

</div>
""",
unsafe_allow_html=True
)



# ==========================================
# Model Overview Cards
# ==========================================

col1, col2, col3 = st.columns(3)



with col1:

    st.markdown(
    """
    <div class="card">

    <h2>&#127919;</h2>

    <h4>Accuracy</h4>

    <h1 style="color:#FFD700;">
    96.5%
    </h1>

    </div>
    """,
    unsafe_allow_html=True
    )



with col2:

    st.markdown(
    """
    <div class="card">

    <h2>&#128640;</h2>

    <h4>Algorithm</h4>

    <h1 style="color:#FFD700;">
    XGBoost
    </h1>

    </div>
    """,
    unsafe_allow_html=True
    )



with col3:

    st.markdown(
    """
    <div class="card">

    <h2>&#9817;</h2>

    <h4>Dataset</h4>

    <h1 style="color:#FFD700;">
    Chess Games
    </h1>

    </div>
    """,
    unsafe_allow_html=True
    )



st.markdown("---")



# ==========================================
# Prediction Button
# ==========================================

predict = st.button(
    "🏆 Predict Winner",
    use_container_width=True,
    key="predict_button"
)



# ==========================================
# Prediction Logic
# ==========================================

if predict:

    try:


        input_data = pd.DataFrame({

            "rated":[rated],

            "turns":[turns],


            "victory_status":[
                victory_encoder.transform(
                    [victory_status]
                )[0]
            ],


            "increment_code":[
                increment_encoder.transform(
                    [increment_code]
                )[0]
            ],


            "white_rating":[white_rating],


            "black_rating":[black_rating],


            "opening_eco":[
                eco_encoder.transform(
                    [opening_eco]
                )[0]
            ],


            "opening_name":[
                opening_encoder.transform(
                    [opening_name]
                )[0]
            ],


            "opening_ply":[opening_ply]

        })



        # Prediction

        prediction = model.predict(
            input_data
        )


        probability = model.predict_proba(
            input_data
        )



        winner = winner_encoder.inverse_transform(
            prediction
        )[0]



        confidence = (
            max(probability[0]) * 100
        )



        # Result Style

        if winner.lower()=="white":

            card_color="#2563EB"

            glow="#60A5FA"

            icon="⚪"



        elif winner.lower()=="black":

            card_color="#111827"

            glow="#6B7280"

            icon="⚫"


        else:
            card_color="#065F46"

            glow="#00FF99"

            icon="🤝"
 

        st.markdown("---")
        
        st.markdown(
    f"""
<div style="background:{card_color};
padding:35px;
border-radius:20px;
text-align:center;
border:2px solid white;
box-shadow:0 0 30px {glow};">

<h2 style="color:white;">🏆 AI Prediction Result</h2>

<h1 style="color:white;font-size:60px;">
{icon} {winner.upper()}
</h1>

<h3 style="color:#FFD700;">
Confidence : {confidence:.2f}%
</h3>

</div>
""",
    unsafe_allow_html=True,
)

        st.write("")

        # ==========================================
        # Confidence Gauge
        # ==========================================

        st.subheader("🎯 Prediction Confidence")

        st.plotly_chart(
            confidence_gauge(confidence),
            use_container_width=True
        )



        # ==========================================
        # Probability
        # ==========================================

        prob_df = pd.DataFrame({
            "Winner": winner_encoder.classes_,
            "Probability": probability[0]
        })

        st.subheader("📊 Prediction Probability")

        st.bar_chart(
            prob_df.set_index("Winner")
        )

        st.subheader("Prediction Details")

        st.dataframe(
            prob_df.style.format({
                "Probability": "{:.4f}"
            }),
            use_container_width=True
        )

        st.success("✅ Prediction completed successfully.")

    except Exception as e:

        st.error(f"Prediction Error: {e}")

        