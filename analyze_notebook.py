import json

def analyze_notebook(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            notebook = json.load(f)
        
        print(f"Notebook: {filepath}")
        print("-" * 30)
        
        for i, cell in enumerate(notebook['cells']):
            cell_type = cell['cell_type']
            source = "".join(cell['source'])
            print(f"Cell {i+1} ({cell_type}):")
            print(source[:500] + "..." if len(source) > 500 else source) # Truncate long cells
            print("-" * 20)
            
    except Exception as e:
        print(f"Error reading notebook: {e}")

if __name__ == "__main__":
    analyze_notebook(r"j:\Projects\Code\brain_tumor_detection__\brain-tumor-classification-with-simple-cnn.ipynb")
