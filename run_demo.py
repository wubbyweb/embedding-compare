#!/usr/bin/env python3

import os
import sys
import subprocess
import webbrowser
import time
import threading
from embedding_comparison import EmbeddingComparison

def check_dependencies():
    """Check if required packages are installed"""
    try:
        import torch
        import transformers
        import sentence_transformers
        import flask
        import numpy
        import sklearn
        print("✅ All dependencies are available")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install requirements: pip install -r requirements.txt")
        return False

def run_comparison_standalone():
    """Run the comparison without the web UI"""
    print("🚀 Running embedding comparison...")
    comparison = EmbeddingComparison()
    results = comparison.run_comparison()
    
    # Generate summary
    summary = comparison.generate_summary_report(results)
    print("\n" + "="*60)
    print(summary)
    print("="*60)
    
    return results

def launch_web_ui():
    """Launch the Flask web application"""
    try:
        from app import app
        print("🌐 Starting web server...")
        print("📊 Open http://localhost:5000 in your browser")
        
        # Auto-open browser after a short delay
        def open_browser():
            time.sleep(2)
            webbrowser.open('http://localhost:5000')
        
        threading.Thread(target=open_browser, daemon=True).start()
        
        app.run(debug=False, host='0.0.0.0', port=5000)
    except Exception as e:
        print(f"❌ Error starting web server: {e}")
        return False

def main():
    print("🧠 Embedding Model Comparison Demo")
    print("=" * 50)
    
    if not check_dependencies():
        sys.exit(1)
    
    print("\nChoose an option:")
    print("1. Run comparison with interactive web UI (recommended)")
    print("2. Run comparison in terminal only")
    print("3. Just launch web UI (if comparison was run before)")
    
    try:
        choice = input("\nEnter choice (1-3): ").strip()
        
        if choice == '1':
            print("\n🚀 Starting interactive web demo...")
            launch_web_ui()
        elif choice == '2':
            print("\n🚀 Running terminal-only comparison...")
            run_comparison_standalone()
        elif choice == '3':
            print("\n🌐 Launching web UI...")
            launch_web_ui()
        else:
            print("❌ Invalid choice. Please run again.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\n👋 Demo stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()