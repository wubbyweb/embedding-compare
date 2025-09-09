import json
import logging
from data_generator import DataGenerator
from embedding_models import EmbeddingEvaluator
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingComparison:
    def __init__(self):
        self.data_generator = DataGenerator()
        self.evaluator = EmbeddingEvaluator()
        self.results = {}
    
    def prepare_data(self) -> list:
        """Generate or load the 1000-line random field content"""
        logger.info("Generating 1000-line random field content...")
        
        # Generate content and split into lines
        content = self.data_generator.generate_1000_line_content()
        lines = content.split('\n')
        
        # Save for reference
        with open('random_field_content.txt', 'w', encoding='utf-8') as f:
            f.write(content)
        
        logger.info(f"Generated {len(lines)} lines of content")
        return lines
    
    def run_comparison(self) -> Dict[str, Any]:
        """Run the complete embedding comparison"""
        try:
            # Prepare data
            texts = self.prepare_data()
            
            # Sample subset for faster processing during demo
            # Use every 10th line to get ~100 samples for quicker results
            sample_texts = texts[::10][:100]  
            logger.info(f"Using {len(sample_texts)} sample texts for comparison")
            
            # Run comparison
            logger.info("Running embedding model comparison...")
            comparison_results = self.evaluator.compare_models(sample_texts)
            
            # Add metadata
            comparison_results['metadata'] = {
                'total_lines': len(texts),
                'sample_size': len(sample_texts),
                'sample_method': 'every_10th_line',
                'content_type': 'random_field_paragraphs'
            }
            
            # Save results
            with open('comparison_results.json', 'w') as f:
                json.dump(comparison_results, f, indent=2)
            
            logger.info("Comparison completed successfully")
            return comparison_results
            
        except Exception as e:
            logger.error(f"Error during comparison: {e}")
            raise e
    
    def generate_summary_report(self, results: Dict[str, Any]) -> str:
        """Generate a text summary of the comparison results"""
        report = []
        report.append("# Embedding Model Comparison Report\n")
        
        # Models info
        report.append("## Models Compared")
        report.append(f"- Gemma Model: {results['gemma']['model_name']}")
        report.append(f"- Nomic Model: {results['nomic']['model_name']}")
        report.append("")
        
        # Dataset info
        metadata = results.get('metadata', {})
        report.append("## Dataset Information")
        report.append(f"- Total lines generated: {metadata.get('total_lines', 'N/A')}")
        report.append(f"- Sample size used: {metadata.get('sample_size', 'N/A')}")
        report.append(f"- Content type: {metadata.get('content_type', 'N/A')}")
        report.append("")
        
        # Performance comparison
        report.append("## Performance Comparison")
        gemma_time = results['gemma']['encoding_time']
        nomic_time = results['nomic']['encoding_time']
        report.append(f"- Gemma encoding time: {gemma_time:.2f} seconds")
        report.append(f"- Nomic encoding time: {nomic_time:.2f} seconds")
        report.append(f"- Speed ratio (Gemma/Nomic): {gemma_time/nomic_time:.2f}x")
        report.append("")
        
        # Embedding dimensions
        report.append("## Embedding Characteristics")
        report.append(f"- Gemma embedding dimension: {results['gemma']['embedding_dim']}")
        report.append(f"- Nomic embedding dimension: {results['nomic']['embedding_dim']}")
        report.append("")
        
        # Similarity metrics
        report.append("## Similarity Analysis")
        for model_name in ['gemma', 'nomic']:
            sim_metrics = results[model_name]['similarity_metrics']
            report.append(f"### {model_name.title()} Model")
            report.append(f"- Mean cosine similarity: {sim_metrics['mean_similarity']:.4f}")
            report.append(f"- Similarity std deviation: {sim_metrics['std_similarity']:.4f}")
            report.append(f"- Similarity range: [{sim_metrics['min_similarity']:.4f}, {sim_metrics['max_similarity']:.4f}]")
            report.append("")
        
        # Cross-model similarity
        cross_sim = results['comparison']['cross_model_similarity']
        report.append("## Cross-Model Agreement")
        report.append(f"- Mean diagonal similarity: {cross_sim['mean']:.4f}")
        report.append(f"- Agreement std deviation: {cross_sim['std']:.4f}")
        report.append(f"- Agreement range: [{cross_sim['min']:.4f}, {cross_sim['max']:.4f}]")
        
        return '\n'.join(report)

if __name__ == "__main__":
    comparison = EmbeddingComparison()
    results = comparison.run_comparison()
    
    # Generate and save summary report
    summary = comparison.generate_summary_report(results)
    with open('comparison_summary.md', 'w') as f:
        f.write(summary)
    
    print("Embedding comparison completed!")
    print(f"Results saved to: comparison_results.json")
    print(f"Summary report saved to: comparison_summary.md")