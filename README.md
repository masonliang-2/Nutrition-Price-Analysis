# Cmpt353Project

Required libraries: pandas, Matplotlib, sklearn, rapidfuzz, tqdm, ollama, (requires mistral to be pulled from ollama: ollama pull mistral)

To run:

run
  cnf_etl.py
  
then run

  hammer_etl.py     #first change the line in the file: HAMMER_PRICE_HISTORY_PATH = "hammer-5-csv/hammer-4-raw-small.csv"

then run

  fuzzy_match_etl.py
  
finally run

  analysis.py
  
 

  

