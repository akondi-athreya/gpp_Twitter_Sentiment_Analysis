import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Sentiment Analyzer", page_icon="✨", layout="wide")

st.markdown(
	"""
	<style>
	@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

	* {
		font-family: 'Space Grotesk', sans-serif;
	}

	:root {
		--orange: #ff6b35;
		--dark: #0d0d0d;
		--light: #ffffff;
		--gray-50: #fafafa;
		--gray-100: #f0f0f0;
		--gray-400: #999999;
	}

	.stApp {
		background: linear-gradient(135deg, var(--light) 0%, #f8f6f3 55%, #f4f2ed 100%);
	}

	body {
		color: var(--dark);
		background: linear-gradient(135deg, var(--light) 0%, #f8f6f3 55%, #f4f2ed 100%);
	}

	h1, h2, h3, h4, h5, h6 {
		color: var(--dark);
		font-weight: 700;
		letter-spacing: -0.3px;
	}

	h1 { font-size: 3.2rem; line-height: 1.1; }
	h2 { font-size: 2.4rem; line-height: 1.2; }
	p { font-size: 0.95rem; line-height: 1.6; color: var(--dark); }

	.stTextArea textarea {
		background: var(--light) !important;
		color: var(--dark) !important;
		border: none !important;
		border-radius: 8px !important;
		padding: 12px 14px !important;
		font-family: 'Space Grotesk', sans-serif !important;
		font-size: 15px !important;
		box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1) !important;
		caret-color: var(--orange) !important;
		transition: box-shadow 200ms ease-out !important;
	}

	.stTextArea textarea::placeholder {
		color: var(--gray-400) !important;
	}

	.stTextArea textarea:focus {
		outline: none !important;
		box-shadow: 0 8px 24px rgba(255, 107, 53, 0.25) !important;
	}

	button {
		background: var(--orange) !important;
		color: white !important;
		border-radius: 8px !important;
		padding: 10px 20px !important;
		border: none !important;
		font-weight: 600 !important;
		font-family: 'Space Grotesk', sans-serif !important;
		font-size: 14px !important;
		box-shadow: 0 8px 20px rgba(255, 107, 53, 0.22) !important;
		transition: all 250ms ease-out !important;
	}

	button:hover {
		background: #e5592f !important;
		transform: translateY(-2px) !important;
		box-shadow: 0 12px 28px rgba(255, 107, 53, 0.3) !important;
	}

	button:active {
		transform: translateY(0) !important;
	}

	.pill {
		display: inline-flex;
		align-items: center;
		gap: 8px;
		padding: 6px 12px;
		border-radius: 6px;
		font-weight: 600;
		font-size: 13px;
	}

	.pill.pos {
		background: rgba(39, 174, 96, 0.15);
		color: #27ae60;
	}

	.pill.neg {
		background: rgba(231, 76, 60, 0.15);
		color: #e74c3c;
	}

	.result-card {
		background: var(--light);
		border-radius: 10px;
		padding: 18px 20px;
		border: 1px solid var(--gray-100);
		box-shadow: 0 10px 28px rgba(0, 0, 0, 0.08);
		margin-top: 16px;
		animation: slideUp 400ms ease-out;
	}

	.confidence {
		font-size: 13px;
		color: var(--gray-400);
		margin-top: 6px;
	}

	@keyframes slideUp {
		from { opacity: 0; transform: translateY(8px); }
		to { opacity: 1; transform: translateY(0); }
	}
	</style>
	""",
	unsafe_allow_html=True,
)

col_title, col_space = st.columns([0.25, 0.75])

with col_title:
	st.markdown(
		"""
		<h1 style="font-size: 2.8rem; margin: 0; padding-top: 0; color: var(--dark); font-weight: 700;">Sentiment</h1>
		<p style="font-size: 1.1rem; margin: 4px 0 0 0; color: var(--gray-400); font-weight: 300;">Analysis</p>
		""",
		unsafe_allow_html=True,
	)

st.divider()

text = st.text_area("", height=180, placeholder="Enter your text here...", label_visibility="collapsed")

col_a, col_b = st.columns(2)
with col_a:
	st.markdown(
		"""
		<div style="background: var(--light); border: 1px solid var(--gray-100); border-radius: 8px; padding: 12px 14px;">
			<p style="font-size: 12px; color: var(--gray-400); margin: 0; font-weight: 500;">QUICK TIP</p>
			<p style="font-size: 13px; margin: 4px 0 0 0; color: var(--dark);">Clear, emotionally-charged text works best.</p>
		</div>
		""",
		unsafe_allow_html=True,
	)
with col_b:
	st.markdown(
		"""
		<div style="background: var(--light); border: 1px solid var(--gray-100); border-radius: 8px; padding: 12px 14px;">
			<p style="font-size: 12px; color: var(--gray-400); margin: 0; font-weight: 500;">MODEL</p>
			<p style="font-size: 13px; margin: 4px 0 0 0; color: var(--dark);">DistilBERT Base Uncased</p>
		</div>
		""",
		unsafe_allow_html=True,
	)

st.markdown("<div class='cta-button'>", unsafe_allow_html=True)
submitted = st.button("Analyze Sentiment", use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

if submitted:
	if not text.strip():
		st.error("✋ Please enter some text to analyze.")
	else:
		try:
			response = requests.post(
				f"{API_URL}/predict",
				json={"text": text},
				timeout=30,
			)
			response.raise_for_status()
			data = response.json()
			sentiment = data["sentiment"].lower()
			confidence = float(data["confidence"])

			if sentiment == "positive":
				pill_class = "pos"
				label = "✓ Positive"
			else:
				pill_class = "neg"
				label = "✗ Negative"

			st.markdown(
				f"""
				<div class="result-card">
					<div class="pill {pill_class}">{label}</div>
					<div class="confidence">Confidence: {confidence:.1%}</div>
				</div>
				""",
				unsafe_allow_html=True,
			)
		except requests.RequestException as exc:
			st.error(f"⚠️ Request failed: {str(exc)}")
