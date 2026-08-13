import pandas as pd
import requests
from typing import TypedDict

from paths import *
from log import setup_logger
logger=setup_logger(LOG_DIR)

logger.info("Initializing FII/DII Extractor Agent")
# Define a generic TypedDict with dynamic keys
class FII_DII_Shareholding(TypedDict, total=False):
    Agent_name: str
    Metrics: str
    ROCE: str
    stocks: str


class FII_DII_ExtractorAgent:
    def __init__(self, ticker: str):
        self.ticker = ticker
    def get_fii_dii_data(self, ticker):
        try:
            logger.info(f"Fetching FII/DII data for ticker: {ticker}")

            # Target URL
            url = f"https://www.screener.in/company/{ticker}/consolidated/"

            # Send GET request with headers
            headers = {"User-Agent": "Mozilla/5.0"}
            response = requests.get(url, headers=headers)

            # Extract all tables using pandas
            tables = pd.read_html(response.text)

            logger.info(f"Found {len(tables)} tables")
            ROCE=[]
            # Show first few rows of each table
            for i, table in enumerate(tables, start=1):
                if i==9:  # Assuming the FII/DII table is the 12th one (this may need adjustment)
                    logger.info(f"Processing Table {i}")
                    ROCE_value=table.iloc[-1, -1]
                    ROCE.append(ROCE_value)
                    #ROCE=pd.concat(Get_ROCE)
                    #print(table.iloc[-1, -1])
                if i==12:  # Assuming the FII/DII table is the 12th one (this may need adjustment)
                    logger.info(f"Returning Table {i}")
                    #print(table.head())
                    return table, ROCE
        except Exception as e:
            logger.error(f"Error fetching FII/DII data for {ticker}: {e}")
            return None, None

        
    def extract_fii_dii_data(self):
        try:
        
            table, ROCE=self.get_fii_dii_data(self.ticker)
            
            # Load Excel file
            #df = pd.read_excel("TCS_screener_data.xlsx", sheet_name="Table_12")
            df=table
            # Rename the first column to 'Metrics' and set as index
            df.rename(columns={df.columns[0]: "Metrics"}, inplace=True)
            df.set_index("Metrics", inplace=True)
            # Get last two columns dynamically
            last_two_cols = df.iloc[:, -2:]
            # Drop rows where index (Metrics) is Government + or Public +
            filtered_df = last_two_cols.drop(index=["Government +", "Public +"], errors="ignore")

            # Convert each row into a TypedDict
            return FII_DII_Shareholding(
                Agent_name="FII_DII_Agent",
                metrics=filtered_df.to_dict(orient="index"),  # Convert DataFrame to dict of dicts
                ROCE=ROCE,
                stocks=self.ticker.split(".")[0])

        except Exception as e:
            logger.error(f"Error processing FII/DII data for {self.ticker}: {e}")
            return None
    

if __name__ == "__main__":
    ticker = "BAJAJ-AUTO"
    fii_dii_agent=FII_DII_ExtractorAgent(ticker)
    data=fii_dii_agent.extract_fii_dii_data()
    print(data)
    with open("fii_dii_data.txt", "w") as f:
        f.write(str(data))  
