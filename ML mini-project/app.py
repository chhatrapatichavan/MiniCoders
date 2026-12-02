"""
app.py — Credit Card Fraud Detection Flask Application
Entry point for the web application.
"""
import os
import io
import logging
from datetime import datetime

import pandas as pd
from flask import (
    Flask, render_template, request, jsonify,
    redirect, url_for, flash, send_file,
)
from werkzeug.utils import secure_filename

from config import config
from src.database import (
    init_db, save_prediction, save_batch_predictions,
    get_history, get_history_stats,
)
from src.data_loader import get_dataset_summary, dataset_exists
from src.evaluate_models import load_model_results, models_trained
from src.prediction import predict_single, predict_batch, available_models, load_metadata
from src.train_models import ensure_project_ready

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"]         = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"]      = config.UPLOAD_FOLDER
app.config["DEBUG"]              = config.DEBUG

os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)

# Initialise database and bootstrap missing data/model artifacts on startup
with app.app_context():
    init_db()
    ensure_project_ready()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_EXTENSIONS
    )


def _parse_feature_form(form) -> dict:
    """Extract and validate all 30 feature columns from a submitted form."""
    result = {}
    for col in config.FEATURE_COLUMNS:
        raw = form.get(col, "").strip()
        if raw == "":
            raise ValueError(f"Field '{col}' is required.")
        try:
            result[col] = float(raw)
        except ValueError:
            raise ValueError(f"Field '{col}' must be a numeric value.")
    return result


# ---------------------------------------------------------------------------
# Context processor — injected into every template
# ---------------------------------------------------------------------------

@app.context_processor
def inject_globals():
    return dict(
        dataset_status_text="Dataset Ready" if dataset_exists() else "Dataset Missing",
        dataset_status_ok=dataset_exists(),
        models_ready=models_trained(),
        available_models_list=available_models(),
        current_year=datetime.utcnow().year,
    )


# ---------------------------------------------------------------------------
# Routes — Dashboard
# ---------------------------------------------------------------------------

@app.route("/")
def dashboard():
    ds_summary = get_dataset_summary()
    model_res  = load_model_results()
    hist_stats = get_history_stats()
    hist_data  = get_history(page=1, per_page=5)
    return render_template(
        "dashboard.html",
        page_title="Dashboard",
        ds_summary=ds_summary,
        model_results=model_res,
        hist_stats=hist_stats,
        recent_predictions=hist_data["records"],
    )


# ---------------------------------------------------------------------------
# Routes — Detect Fraud
# ---------------------------------------------------------------------------

@app.route("/detect")
def detect():
    return render_template(
        "detect.html",
        page_title="Detect Fraud",
        feature_columns=config.FEATURE_COLUMNS,
        available_models=available_models(),
    )


@app.route("/predict", methods=["POST"])
def predict():
    model_name   = request.form.get("model_name", "random_forest")
    input_method = request.form.get("input_method", "form")

    if model_name not in config.MODEL_FILES:
        flash("Invalid model selection.", "danger")
        return redirect(url_for("detect"))

    # ---- CSV upload path ----
    if input_method == "csv":
        if "csv_file" not in request.files:
            flash("No file uploaded.", "danger")
            return redirect(url_for("detect"))
        f = request.files["csv_file"]
        if f.filename == "":
            flash("No file selected.", "danger")
            return redirect(url_for("detect"))
        if not allowed_file(f.filename):
            flash("Only CSV files are accepted.", "danger")
            return redirect(url_for("detect"))
        try:
            df = pd.read_csv(io.StringIO(f.stream.read().decode("utf-8")))
            if config.TARGET_COLUMN in df.columns:
                df = df.drop(columns=[config.TARGET_COLUMN])
            missing_cols = [c for c in config.FEATURE_COLUMNS if c not in df.columns]
            if missing_cols:
                flash(f"CSV is missing columns: {missing_cols}", "danger")
                return redirect(url_for("detect"))
            if len(df) < 1:
                flash("CSV file is empty.", "danger")
                return redirect(url_for("detect"))
            row    = df.iloc[0].to_dict()
            result = predict_single(row, model_name)
            save_prediction(result, source="single_csv")
            return render_template(
                "detect.html",
                page_title="Detect Fraud",
                feature_columns=config.FEATURE_COLUMNS,
                available_models=available_models(),
                result=result,
            )
        except Exception as exc:
            logger.error("CSV prediction error: %s", exc)
            flash(f"Error processing CSV: {exc}", "danger")
            return redirect(url_for("detect"))

    # ---- Manual form path ----
    try:
        feature_dict = _parse_feature_form(request.form)
        result = predict_single(feature_dict, model_name)
        save_prediction(result, source="manual_form")
        return render_template(
            "detect.html",
            page_title="Detect Fraud",
            feature_columns=config.FEATURE_COLUMNS,
            available_models=available_models(),
            result=result,
        )
    except ValueError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("detect"))
    except FileNotFoundError as exc:
        flash(str(exc), "warning")
        return redirect(url_for("detect"))
    except Exception as exc:
        logger.error("Prediction error: %s", exc)
        flash(f"Prediction failed: {exc}", "danger")
        return redirect(url_for("detect"))


# ---------------------------------------------------------------------------
# Routes — Batch Analysis
# ---------------------------------------------------------------------------

@app.route("/batch")
def batch():
    return render_template(
        "batch_analysis.html",
        page_title="Batch Analysis",
        available_models=available_models(),
    )


@app.route("/batch-predict", methods=["POST"])
def batch_predict():
    model_name = request.form.get("model_name", "random_forest")

    if "batch_file" not in request.files:
        flash("No file uploaded.", "danger")
        return redirect(url_for("batch"))

    f = request.files["batch_file"]
    if f.filename == "":
        flash("No file selected.", "danger")
        return redirect(url_for("batch"))
    if not allowed_file(f.filename):
        flash("Only CSV files are accepted.", "danger")
        return redirect(url_for("batch"))

    try:
        df = pd.read_csv(io.StringIO(f.stream.read().decode("utf-8")))

        if len(df) == 0:
            flash("Uploaded CSV is empty.", "danger")
            return redirect(url_for("batch"))
        if len(df) > 10000:
            flash("Batch file exceeds the 10,000 row limit.", "danger")
            return redirect(url_for("batch"))

        results_df = predict_batch(df, model_name)
        save_batch_predictions(results_df, model_name)

        total   = len(results_df)
        fraud_c = int((results_df["Predicted_Class"] == 1).sum())
        legit_c = total - fraud_c
        fraud_p = round(fraud_c / total * 100, 2) if total else 0

        return render_template(
            "batch_analysis.html",
            page_title="Batch Analysis",
            available_models=available_models(),
            results=results_df.to_dict(orient="records"),
            total=total,
            fraud_count=fraud_c,
            legit_count=legit_c,
            fraud_pct=fraud_p,
            model_name=model_name,
            results_json=results_df.to_json(orient="records"),
        )
    except ValueError as exc:
        flash(str(exc), "danger")
        return redirect(url_for("batch"))
    except FileNotFoundError as exc:
        flash(str(exc), "warning")
        return redirect(url_for("batch"))
    except Exception as exc:
        logger.error("Batch prediction error: %s", exc)
        flash(f"Error: {exc}", "danger")
        return redirect(url_for("batch"))


@app.route("/batch-download", methods=["POST"])
def batch_download():
    """Return batch results as a downloadable CSV."""
    results_json = request.form.get("results_json", "[]")
    try:
        df  = pd.read_json(io.StringIO(results_json), orient="records")
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        return send_file(
            buf,
            mimetype="text/csv",
            as_attachment=True,
            download_name="batch_predictions.csv",
        )
    except Exception as exc:
        flash(f"Download error: {exc}", "danger")
        return redirect(url_for("batch"))


# ---------------------------------------------------------------------------
# Routes — Model Performance
# ---------------------------------------------------------------------------

@app.route("/performance")
def performance():
    model_res = load_model_results()
    meta      = load_metadata()
    return render_template(
        "model_performance.html",
        page_title="Model Performance",
        model_results=model_res,
        metadata=meta,
        available_models=available_models(),
    )


# ---------------------------------------------------------------------------
# Routes — Transaction History
# ---------------------------------------------------------------------------

@app.route("/history")
def history():
    page         = max(1, int(request.args.get("page", 1)))
    filter_class = request.args.get("filter", "all")
    search       = request.args.get("search", "")
    data         = get_history(page=page, per_page=20,
                               filter_class=filter_class, search=search)
    return render_template(
        "history.html",
        page_title="Transaction History",
        **data,
        filter_class=filter_class,
        search=search,
    )


# ---------------------------------------------------------------------------
# Routes — About
# ---------------------------------------------------------------------------

@app.route("/about")
def about():
    return render_template("about.html", page_title="About Project")


# ---------------------------------------------------------------------------
# API — Dashboard data for Chart.js
# ---------------------------------------------------------------------------

@app.route("/api/dashboard-data")
def api_dashboard_data():
    return jsonify({
        "dataset":       get_dataset_summary(),
        "model_results": load_model_results(),
    })


@app.route("/favicon.ico")
def favicon():
    return send_file(os.path.join("static", "favicon.svg"), mimetype="image/svg+xml")


@app.route("/_stcore/health")
def stcore_health():
    return jsonify({"status": "ok"})


@app.route("/_stcore/host-config")
def stcore_host_config():
    return jsonify({"status": "ok", "host": "127.0.0.1", "port": 5000})


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(_e):
    return render_template("404.html"), 404


@app.errorhandler(500)
def server_error(e):
    logger.error("500 error: %s", e)
    return render_template("500.html"), 500


@app.errorhandler(413)
def too_large(_e):
    flash("Uploaded file is too large (max 50 MB).", "danger")
    return redirect(request.referrer or url_for("dashboard"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    host = os.environ.get("FLASK_RUN_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    try:
        app.run(debug=config.DEBUG, host=host, port=port)
    except OSError as exc:
        logger.warning(
            "Primary bind to %s:%s failed (%s). Falling back to localhost:5000.",
            host,
            port,
            exc,
        )
        app.run(debug=config.DEBUG, host="127.0.0.1", port=5000)
