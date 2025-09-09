from flask import Flask, render_template, jsonify
from flask_cors import CORS
import json
import os
from embedding_comparison import EmbeddingComparison

app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/compare', methods=['POST'])
def compare_embeddings():
    try:
        # Initialize comparison
        comparison = EmbeddingComparison()
        
        # Run comparison
        results = comparison.run_comparison()
        
        return jsonify({
            'success': True,
            'results': results
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/results')
def get_results():
    try:
        if os.path.exists('comparison_results.json'):
            with open('comparison_results.json', 'r') as f:
                results = json.load(f)
            return jsonify({
                'success': True,
                'results': results
            })
        else:
            return jsonify({
                'success': False,
                'error': 'No results found. Run comparison first.'
            })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=3000)