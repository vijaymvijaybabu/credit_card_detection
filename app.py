"""
Credit Card Fraud Detection - Web Application
Flask backend with SQLite database
"""

from flask import Flask, render_template, request, jsonify
import sqlite3
import os
from werkzeug.utils import secure_filename
from fraud_detector import FraudDetector
from datetime import datetime

app = Flask(__name__)

# ============================================
# CONFIGURATION
# ============================================

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'csv'}
DB_NAME = 'fraud_detection.db'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

detector = FraudDetector()

# ============================================
# DATABASE FUNCTIONS
# ============================================

def init_database():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS upload_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            total_transactions INTEGER,
            fraud_count INTEGER,
            legitimate_count INTEGER,
            fraud_percentage REAL,
            upload_date DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS detected_frauds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            upload_id INTEGER,
            transaction_id TEXT,
            amount REAL,
            fraud_probability REAL,
            detection_date DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()

def save_upload_record(filename, total, fraud_count, legitimate_count, fraud_percentage):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO upload_history 
        (filename, total_transactions, fraud_count, legitimate_count, fraud_percentage)
        VALUES (?, ?, ?, ?, ?)
    ''', (filename, total, fraud_count, legitimate_count, fraud_percentage))
    upload_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return upload_id

def save_fraud_records(upload_id, frauds):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    for f in frauds:
        cursor.execute('''
            INSERT INTO detected_frauds
            (upload_id, transaction_id, amount, fraud_probability)
            VALUES (?, ?, ?, ?)
        ''', (upload_id, f['transaction_id'], f['amount'], f['probability']))
    conn.commit()
    conn.close()

def get_upload_history():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM upload_history ORDER BY id DESC LIMIT 20')
    rows = cursor.fetchall()
    conn.close()

    history = []
    for r in rows:
        history.append({
            'id': r[0],
            'filename': r[1],
            'total_transactions': r[2],
            'fraud_count': r[3],
            'legitimate_count': r[4],
            'fraud_percentage': r[5],
            'upload_date': r[6]
        })
    return history

def get_statistics():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute('SELECT COUNT(*) FROM upload_history')
    total_uploads = cursor.fetchone()[0]

    cursor.execute('SELECT SUM(total_transactions) FROM upload_history')
    total_transactions = cursor.fetchone()[0] or 0

    cursor.execute('SELECT SUM(fraud_count) FROM upload_history')
    total_frauds = cursor.fetchone()[0] or 0

    cursor.execute('SELECT SUM(amount) FROM detected_frauds')
    total_fraud_amount = cursor.fetchone()[0] or 0

    conn.close()

    return {
        'total_uploads': total_uploads,
        'total_transactions': total_transactions,
        'total_frauds': total_frauds,
        'total_fraud_amount': round(total_fraud_amount, 2)
    }

def clear_all_data():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('DELETE FROM detected_frauds')
    cursor.execute('DELETE FROM upload_history')
    conn.commit()
    conn.close()

# ============================================
# HELPERS
# ============================================

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============================================
# ROUTES
# ============================================

@app.route('/')
def index():
    return render_template(
        'index.html',
        stats=get_statistics(),
        history=get_upload_history()
    )

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'})
    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': 'Only CSV files allowed'})

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    results = detector.analyze_csv(filepath)
    if not results['success']:
        return jsonify(results)

    upload_id = save_upload_record(
        filename,
        results['total_transactions'],
        results['fraud_count'],
        results['legitimate_count'],
        results['fraud_percentage']
    )

    if results['frauds']:
        save_fraud_records(upload_id, results['frauds'])

    # ============================
    # BUILD GRAPH DATA
    # ============================

    line_amounts = []
    fraud_flags = []

    for tx in results['transactions']:
        line_amounts.append(tx['amount'])
        fraud_flags.append(1 if tx['is_fraud'] else 0)

    return jsonify({
        'success': True,
        'upload_id': upload_id,
        'total_transactions': results['total_transactions'],
        'fraud_count': results['fraud_count'],
        'legitimate_count': results['legitimate_count'],
        'fraud_percentage': results['fraud_percentage'],
        'frauds': results['frauds'][:50],

        # COUNT CHART
        'chart': {
            'legitimate': results['legitimate_count'],
            'fraud': results['fraud_count']
        },

        # AMOUNT BAR
        'amounts': {
            'legitimate': results['legitimate_amount'],
            'fraud': results['total_fraud_amount']
        },

        # LINE GRAPH
        'line': {
            'amounts': line_amounts,
            'fraud_flags': fraud_flags
        }
    })

@app.route('/history')
def history():
    return jsonify(get_upload_history())

@app.route('/stats')
def stats():
    return jsonify(get_statistics())

@app.route('/clear', methods=['POST'])
def clear():
    clear_all_data()
    return jsonify({'success': True})

# ============================================
# RUN
# ============================================

if __name__ == '__main__':
    init_database()
    print("==============================================")
    print(" CREDIT CARD FRAUD DETECTION SYSTEM ")
    print(" http://127.0.0.1:5000 ")
    print("==============================================")
    app.run(debug=True)
