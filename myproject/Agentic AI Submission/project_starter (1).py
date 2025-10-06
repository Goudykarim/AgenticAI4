import pandas as pd
import numpy as np
import os
import time
import dotenv
import ast
import asyncio
import threading
import itertools
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union, Literal

from sqlalchemy import create_engine, Engine
from pydantic import BaseModel, Field
from pydantic_ai.agent import Agent
from pydantic_ai.exceptions import UnexpectedModelBehavior
from openai import OpenAI

# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    np.random.seed(seed)
    num_items = int(len(paper_supplies) * coverage)
    selected_indices = np.random.choice(range(len(paper_supplies)), size=num_items, replace=False)
    selected_items = [paper_supplies[i] for i in selected_indices]
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),
            "min_stock_level": np.random.randint(50, 150)
        })
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    try:
        transactions_schema = pd.DataFrame({"id": [], "item_name": [], "transaction_type": [], "units": [], "price": [], "transaction_date": []})
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)
        initial_date = datetime(2025, 1, 1).isoformat()
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))
        quotes_df = quotes_df[["request_id", "total_amount", "quote_explanation", "order_date", "job_type", "order_size", "event_type"]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)
        initial_transactions = []
        initial_transactions.append({"item_name": None, "transaction_type": "sales", "units": None, "price": 50000.0, "transaction_date": initial_date})
        for _, item in inventory_df.iterrows():
            initial_transactions.append({"item_name": item["item_name"], "transaction_type": "stock_orders", "units": item["current_stock"], "price": item["current_stock"] * item["unit_price"], "transaction_date": initial_date})
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)
        return db_engine
    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(item_name: str, transaction_type: str, quantity: int, price: float, date: Union[str, datetime]) -> int:
    try:
        date_str = date.isoformat() if isinstance(date, datetime) else date
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")
        transaction = pd.DataFrame([{"item_name": item_name, "transaction_type": transaction_type, "units": quantity, "price": price, "transaction_date": date_str}])
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])
    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    query = """
        SELECT item_name, SUM(CASE WHEN transaction_type = 'stock_orders' THEN units WHEN transaction_type = 'sales' THEN -units ELSE 0 END) as stock
        FROM transactions WHERE item_name IS NOT NULL AND transaction_date <= :as_of_date GROUP BY item_name HAVING stock > 0
    """
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()
    stock_query = """
        SELECT item_name, COALESCE(SUM(CASE WHEN transaction_type = 'stock_orders' THEN units WHEN transaction_type = 'sales' THEN -units ELSE 0 END), 0) AS current_stock
        FROM transactions WHERE item_name = :item_name AND transaction_date <= :as_of_date
    """
    return pd.read_sql(stock_query, db_engine, params={"item_name": item_name, "as_of_date": as_of_date})

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        input_date_dt = datetime.now()
    if quantity <= 10: days = 0
    elif quantity <= 100: days = 1
    elif quantity <= 1000: days = 4
    else: days = 7
    delivery_date_dt = input_date_dt + timedelta(days=days)
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    try:
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()
        transactions = pd.read_sql("SELECT * FROM transactions WHERE transaction_date <= :as_of_date", db_engine, params={"as_of_date": as_of_date})
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)
        return 0.0
    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0

def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    if isinstance(as_of_date, datetime): as_of_date = as_of_date.isoformat()
    cash = get_cash_balance(as_of_date)
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value
        inventory_summary.append({"item_name": item["item_name"], "stock": stock, "unit_price": item["unit_price"], "value": item_value})
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date GROUP BY item_name ORDER BY total_revenue DESC LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")
    return {"as_of_date": as_of_date, "cash_balance": cash, "inventory_value": inventory_value, "total_assets": cash + inventory_value, "inventory_summary": inventory_summary, "top_selling_products": top_selling_products}

def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    conditions = []
    params = {}
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(f"(LOWER(qr.response) LIKE :{param_name} OR LOWER(q.quote_explanation) LIKE :{param_name})")
        params[param_name] = f"%{term.lower()}%"
    where_clause = " AND ".join(conditions) if conditions else "1=1"
    query = f"""
        SELECT qr.response AS original_request, q.total_amount, q.quote_explanation, q.job_type, q.order_size, q.event_type, q.order_date
        FROM quotes q JOIN quote_requests qr ON q.request_id = qr.id WHERE {where_clause} ORDER BY q.order_date DESC LIMIT {limit}
    """
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
# STANDOUT FEATURE: Animation
########################
def thinking_animation():
    """A simple terminal animation to show while agents are thinking."""
    global thinking
    spinner = itertools.cycle(['|', '/', '-', '\\'])
    while thinking:
        print(f"\rThinking... {next(spinner)}", end="", flush=True)
        time.sleep(0.1)
    print("\r", end="")

########################
# YOUR MULTI AGENT STARTS HERE
########################

# --- 1. Environment Setup and API Configuration ---
dotenv.load_dotenv()
os.environ["OPENAI_BASE_URL"] = "https://openai.vocareum.com/v1"
os.environ["OPENAI_API_KEY"] = os.getenv("UDACITY_OPENAI_API_KEY")

# --- 2. Pydantic Models for Structured Tool Inputs ---
class InventoryCheckInput(BaseModel):
    item_name: str = Field(..., description="The specific name of the paper item to check.")
    as_of_date: str = Field(..., description="The date of the inquiry in YYYY-MM-DD format.")

class QuoteHistoryInput(BaseModel):
    search_terms: List[str] = Field(..., description="A list of keywords to search for in past quotes.")

class FinalizeTransactionInput(BaseModel):
    item_name: str = Field(..., description="The name of the item being sold.")
    quantity: int = Field(..., description="The number of units sold.")
    price: float = Field(..., description="The total sale price.")
    date: str = Field(..., description="The date of the transaction in YYYY-MM-DD format.")

class ReportInput(BaseModel):
    as_of_date: str = Field(..., description="The date for the report in YYYY-MM-DD format.")

class OrchestratorNextStep(BaseModel):
    agent: Literal["Inventory", "Quoting", "Sales", "Customer"] = Field(..., description="The next agent to call or 'Customer' to respond.")
    prompt: str = Field(..., description="The detailed prompt or question for the next agent, or the final response for the customer.")

# --- 3. Tool Function Definitions ---
def get_inventory_levels(params: InventoryCheckInput) -> str:
    inventory_dict = get_all_inventory(as_of_date=params.as_of_date)
    if not inventory_dict:
        return "There are currently no items in stock."
    return "Current inventory:\n" + "\n".join(f"- {item}: {stock} units" for item, stock in inventory_dict.items())

def check_specific_item_stock(params: InventoryCheckInput) -> str:
    stock_df = get_stock_level(item_name=params.item_name, as_of_date=params.as_of_date)
    stock_level = int(stock_df["current_stock"].iloc[0])
    inventory_info_df = pd.read_sql("SELECT min_stock_level, unit_price FROM inventory WHERE item_name = :item", db_engine, params={"item": params.item_name})
    if inventory_info_df.empty:
        return f"Item '{params.item_name}' not found in our inventory catalog."
    min_stock = int(inventory_info_df["min_stock_level"].iloc[0])
    unit_price = float(inventory_info_df["unit_price"].iloc[0])
    response = f"We have {stock_level} units of {params.item_name} in stock."
    if stock_level < min_stock:
        reorder_qty = 500
        reorder_cost = reorder_qty * unit_price
        cash_balance = get_cash_balance(params.as_of_date)
        delivery_date = get_supplier_delivery_date(params.as_of_date, reorder_qty)
        response += f"\nThis is below the minimum stock level of {min_stock}. "
        if cash_balance >= reorder_cost:
            response += f"A reorder should be placed. Estimated delivery for {reorder_qty} units is {delivery_date}."
        else:
            response += f"A reorder is needed, but the current cash balance of ${cash_balance:.2f} is insufficient to cover the estimated cost of ${reorder_cost:.2f}."
    return response

def find_historical_quotes(params: QuoteHistoryInput) -> str:
    quotes = search_quote_history(search_terms=params.search_terms)
    if not quotes:
        return "No relevant historical quotes found."
    return "Found historical quotes:\n" + "\n".join(f"- Request: '{q['original_request']}', Amount: ${q['total_amount']:.2f}" for q in quotes)

def finalize_sale(params: FinalizeTransactionInput) -> str:
    try:
        stock_df = get_stock_level(item_name=params.item_name, as_of_date=params.date)
        available_stock = int(stock_df["current_stock"].iloc[0])
        if available_stock < params.quantity:
            return f"Error: Insufficient stock for {params.item_name}. Available: {available_stock}, Requested: {params.quantity}."
        transaction_id = create_transaction(item_name=params.item_name, transaction_type="sales", quantity=params.quantity, price=params.price, date=params.date)
        return f"Success: Sale finalized with transaction ID {transaction_id}."
    except Exception as e:
        return f"Error finalizing transaction: {e}"

def get_financial_and_inventory_report(params: ReportInput) -> str:
    """Gets the full financial and inventory report for a given date."""
    report = generate_financial_report(as_of_date=params.as_of_date)
    return f"Financial Report for {params.as_of_date}:\n- Cash Balance: ${report['cash_balance']:.2f}\n- Inventory Value: ${report['inventory_value']:.2f}\n- Total Assets: ${report['total_assets']:.2f}"

async def run_agent_with_retry(agent, prompt, max_retries=3, **kwargs):
    """Helper function to run an agent with retry logic and animation."""
    global thinking
    last_exception = None
    for attempt in range(max_retries):
        try:
            thinking = True
            animation_thread = threading.Thread(target=thinking_animation)
            animation_thread.start()
            try:
                result = await agent.run(prompt, **kwargs)
                return result
            finally:
                thinking = False
                animation_thread.join()
        except UnexpectedModelBehavior as e:
            last_exception = e
            wait_time = 2 ** attempt
            print(f"\rAPI Error encountered. Retrying in {wait_time}s... (Attempt {attempt + 1}/{max_retries})")
            await asyncio.sleep(wait_time)
    raise last_exception

# --- 4. Agent Definitions ---
class MultiAgentSystem:
    def __init__(self):
        self.conversation_history = []
        self.orchestrator = Agent("openai:gpt-4", system_prompt="You are the central orchestrator... Provide a clear, concise prompt for the next agent to act upon.")
        self.inventory_agent = Agent("openai:gpt-4", system_prompt="You are an inventory specialist...", tools=[get_inventory_levels, check_specific_item_stock])
        self.quoting_agent = Agent("openai:gpt-4", system_prompt="You are a quoting specialist...", tools=[check_specific_item_stock, find_historical_quotes])
        self.sales_agent = Agent("openai:gpt-4", system_prompt="You are a sales processing agent...", tools=[finalize_sale])
        self.business_advisor_agent = Agent("openai:gpt-4", system_prompt="You are a proactive business advisor... analyze the company's financial health... provide actionable recommendations.", tools=[get_financial_and_inventory_report])

    async def run(self, initial_prompt: str, max_turns: int = 5):
        self.conversation_history.append(f"Customer: {initial_prompt}")
        for turn in range(max_turns):
            print(f"\n--- Turn {turn+1} ---")
            run_result = await run_agent_with_retry(
                self.orchestrator,
                "\n".join(self.conversation_history),
                output_type=OrchestratorNextStep
            )
            next_step: OrchestratorNextStep = run_result.output
            print(f"Orchestrator decision: Call '{next_step.agent}' with prompt: '{next_step.prompt}'")
            self.conversation_history.append(f"Orchestrator -> {next_step.agent}: {next_step.prompt}")
            if next_step.agent == "Customer":
                customer_service_prompt = f"You are a friendly and helpful customer service agent. Your internal system has provided the following response. Please rephrase it in a polite and professional way for the customer, including a friendly closing. System response: '{next_step.prompt}'"
                final_response_result = await run_agent_with_retry(self.orchestrator, customer_service_prompt)
                final_response = final_response_result.output if hasattr(final_response_result, 'output') else str(final_response_result)
                print(f"Final Response: {final_response}")
                return final_response
            worker_response_result = ""
            if next_step.agent == "Inventory":
                worker_response_result = await run_agent_with_retry(self.inventory_agent, next_step.prompt)
            elif next_step.agent == "Quoting":
                worker_response_result = await run_agent_with_retry(self.quoting_agent, next_step.prompt)
            elif next_step.agent == "Sales":
                worker_response_result = await run_agent_with_retry(self.sales_agent, next_step.prompt)
            
            worker_response = worker_response_result.output if hasattr(worker_response_result, 'output') else str(worker_response_result)
            print(f"{next_step.agent} Agent Response: {worker_response}")
            self.conversation_history.append(f"{next_step.agent} Response: {worker_response}")
        return "The process timed out after multiple steps."

# --- 5. Main Test Harness ---
async def run_test_scenarios():
    print("Initializing Database...")
    init_database(db_engine)
    quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
    quote_requests_sample["request_date"] = pd.to_datetime(quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce").dropna()
    quote_requests_sample = quote_requests_sample.sort_values("request_date")
    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")
        print(f"\n\n{'='*20} Request {idx+1} {'='*20}")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        request_with_date = f"{row['request']} (Today's date is {request_date})."
        
        response = ""
        business_advice = ""
        try:
            agent_system = MultiAgentSystem()
            response = await agent_system.run(initial_prompt=request_with_date)
            advisor_prompt = f"A customer interaction just concluded with the following final response: '{response}'. Please analyze the latest financial and inventory report for {request_date} and provide any business advice or warnings."
            business_advice_result = await run_agent_with_retry(agent_system.business_advisor_agent, advisor_prompt)
            business_advice = business_advice_result.output if hasattr(business_advice_result, 'output') else str(business_advice_result)
            print(f"\n--- Business Advisor's Analysis ---")
            print(business_advice)
        except UnexpectedModelBehavior as e:
            print(f"\n--- ERROR ---")
            print(f"API call failed after multiple retries: {e}. Skipping to the next request.")
            response = "API Error: Could not get a valid response from the model."
            business_advice = "Could not generate advice due to API error."

        report = generate_financial_report(request_date)
        print(f"\n--- Request {idx+1} Summary ---")
        print(f"Final Response to Customer: {response}")
        results.append({"request_id": row.get("id", idx + 1), "request_date": request_date, "cash_balance": report['cash_balance'], "inventory_value": report['inventory_value'], "response": response, "business_advice": business_advice})
    
    final_report = generate_financial_report(quote_requests_sample["request_date"].max().strftime("%Y-%m-%d"))
    print(f"\n===== FINAL FINANCIAL REPORT =====\nFinal Cash: ${final_report['cash_balance']:.2f}\nFinal Inventory: ${final_report['inventory_value']:.2f}")
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    print("\nEvaluation complete. Results saved to test_results.csv")

if __name__ == "__main__":
    thinking = False
    asyncio.run(run_test_scenarios())

