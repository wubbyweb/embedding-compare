import random
import string

class DataGenerator:
    def __init__(self):
        # Various field domains for random content
        self.domains = {
            'technology': [
                'artificial intelligence', 'machine learning', 'neural networks', 'deep learning',
                'computer vision', 'natural language processing', 'robotics', 'quantum computing',
                'blockchain', 'cryptocurrency', 'cloud computing', 'edge computing', 'IoT',
                'cybersecurity', 'data science', 'big data', 'algorithms', 'software engineering'
            ],
            'science': [
                'physics', 'chemistry', 'biology', 'astronomy', 'geology', 'meteorology',
                'genetics', 'molecular biology', 'quantum mechanics', 'thermodynamics',
                'electromagnetic fields', 'particle physics', 'organic chemistry', 'biochemistry'
            ],
            'medicine': [
                'cardiology', 'neurology', 'oncology', 'immunology', 'pharmacology',
                'pathology', 'radiology', 'surgery', 'pediatrics', 'geriatrics',
                'infectious diseases', 'mental health', 'public health', 'epidemiology'
            ],
            'business': [
                'marketing', 'finance', 'accounting', 'management', 'strategy',
                'operations', 'supply chain', 'human resources', 'economics',
                'entrepreneurship', 'innovation', 'leadership', 'project management'
            ],
            'environment': [
                'climate change', 'renewable energy', 'sustainability', 'conservation',
                'biodiversity', 'ecosystem', 'pollution', 'waste management',
                'green technology', 'carbon footprint', 'environmental policy'
            ]
        }
        
        self.connectors = [
            'furthermore', 'however', 'consequently', 'nevertheless', 'moreover',
            'additionally', 'similarly', 'conversely', 'therefore', 'thus',
            'subsequently', 'meanwhile', 'alternatively', 'specifically',
            'particularly', 'notably', 'significantly', 'essentially'
        ]
        
        self.sentence_starters = [
            'Research indicates that', 'Studies have shown that', 'Evidence suggests that',
            'It is widely recognized that', 'Experts believe that', 'Recent findings demonstrate that',
            'Analysis reveals that', 'Data confirms that', 'Observations indicate that',
            'Investigation shows that', 'Assessment proves that', 'Evaluation demonstrates that'
        ]

    def generate_sentence(self, domain_terms):
        starter = random.choice(self.sentence_starters)
        terms = random.sample(domain_terms, min(3, len(domain_terms)))
        
        sentence_patterns = [
            f"{starter} {terms[0]} plays a crucial role in {terms[1]} and {terms[2]}.",
            f"The relationship between {terms[0]} and {terms[1]} significantly impacts {terms[2]}.",
            f"Advanced {terms[0]} techniques are revolutionizing {terms[1]} applications in {terms[2]}.",
            f"Understanding {terms[0]} is essential for developing effective {terms[1]} solutions.",
            f"Integration of {terms[0]} with {terms[1]} creates new opportunities in {terms[2]}.",
            f"The evolution of {terms[0]} has transformed traditional approaches to {terms[1]}.",
            f"Innovative {terms[0]} methodologies enhance {terms[1]} performance and efficiency."
        ]
        
        return random.choice(sentence_patterns)

    def generate_paragraph(self, sentences_count=5):
        # Mix terms from different domains
        all_terms = []
        for domain_terms in self.domains.values():
            all_terms.extend(domain_terms)
        
        paragraph = []
        for i in range(sentences_count):
            sentence = self.generate_sentence(all_terms)
            
            # Add connector for flow (except first sentence)
            if i > 0 and random.random() > 0.3:
                connector = random.choice(self.connectors)
                sentence = f"{connector}, " + sentence.lower()
            
            paragraph.append(sentence)
        
        return ' '.join(paragraph)

    def generate_1000_line_content(self):
        content_lines = []
        
        for line_num in range(1000):
            # Vary paragraph length
            sentences_per_paragraph = random.randint(3, 8)
            paragraph = self.generate_paragraph(sentences_per_paragraph)
            
            # Add some variation in formatting
            if random.random() > 0.9:  # 10% chance of bullet point
                paragraph = f"• {paragraph}"
            elif random.random() > 0.95:  # 5% chance of numbered point
                paragraph = f"{line_num + 1}. {paragraph}"
            
            content_lines.append(paragraph)
        
        return '\n'.join(content_lines)

    def save_content(self, filename='random_field_content.txt'):
        content = self.generate_1000_line_content()
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
        return content

if __name__ == "__main__":
    generator = DataGenerator()
    content = generator.save_content()
    print(f"Generated {len(content.split())} words across 1000 lines")
    print("Sample content:")
    print(content[:500] + "...")