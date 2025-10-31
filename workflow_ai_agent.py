import streamlit as st
import psycopg2
from psycopg2.extras import RealDictCursor
from groq import Groq
import json
from datetime import datetime, timedelta
import pandas as pd
import os
from dotenv import load_dotenv
from datetime import datetime, date, timedelta

# Load environment variables
load_dotenv()

# Page config
st.set_page_config(page_title="AI Company Assistant", page_icon="🤖", layout="wide")

# Database connection
@st.cache_resource
def get_db_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        database=os.getenv("POSTGRES_DB", "mydb"),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD"),
        port=os.getenv("POSTGRES_PORT", 5432),
        cursor_factory=RealDictCursor
    )

# Initialize Groq client
@st.cache_resource
def get_groq_client():
    return Groq(api_key=os.getenv("GROQ_API_KEY"))

# Get company context from database
def get_company_context(user_id=None):
    conn = get_db_connection()
    cur = conn.cursor()
    
    context = {}
    
    # Get all employees
    cur.execute("SELECT * FROM employees ORDER BY name")
    context['employees'] = cur.fetchall()
    
    # Get availability for next 14 days
    cur.execute("""
        SELECT e.name, e.role, a.date, a.status, a.hours_available, a.notes
        FROM availability a
        JOIN employees e ON a.employee_id = e.id
        WHERE a.date >= CURRENT_DATE AND a.date <= CURRENT_DATE + 14
        ORDER BY a.date, e.name
    """)
    context['availability'] = cur.fetchall()
    
    # Get upcoming holidays
    cur.execute("""
        SELECT e.name, e.role, h.start_date, h.end_date, h.type, h.reason
        FROM holidays h
        JOIN employees e ON h.employee_id = e.id
        WHERE h.end_date >= CURRENT_DATE
        ORDER BY h.start_date
    """)
    context['holidays'] = cur.fetchall()
    
    # Get active tasks
    cur.execute("""
        SELECT t.id, t.title, t.description, t.priority, t.status, t.due_date, 
               t.estimated_hours, e.name as assigned_to, c.name as created_by
        FROM tasks t
        LEFT JOIN employees e ON t.assigned_to = e.id
        LEFT JOIN employees c ON t.created_by = c.id
        WHERE t.status != 'completed'
        ORDER BY 
            CASE t.priority 
                WHEN 'urgent' THEN 1 
                WHEN 'high' THEN 2 
                WHEN 'medium' THEN 3 
                WHEN 'low' THEN 4 
            END,
            t.due_date
    """)
    context['tasks'] = cur.fetchall()
    
    # Get workload summary
    cur.execute("""
        SELECT e.name, e.role, 
               COUNT(t.id) as task_count,
               SUM(t.estimated_hours) as total_hours
        FROM employees e
        LEFT JOIN tasks t ON e.id = t.assigned_to AND t.status != 'completed'
        GROUP BY e.id, e.name, e.role
        ORDER BY total_hours DESC NULLS LAST
    """)
    context['workload'] = cur.fetchall()
    
    cur.close()
    return context

from decimal import Decimal


# Build AI system prompt
def build_system_prompt(context):
    def safe_json(data, limit=1500):
        """Safely convert objects (date, datetime, timedelta, Decimal) to strings before dumping."""
        return json.dumps([
            {
                k: (
                    str(v)
                    if isinstance(v, (datetime, date, timedelta, Decimal))
                    else v
                )
                for k, v in item.items()
            }
            for item in data
        ], indent=2)[:limit]

    return f"""You are an intelligent AI assistant for a company. You help with task management, 
team coordination, scheduling, and resource planning.

CURRENT DATA (as of {datetime.now().strftime('%Y-%m-%d')}): 

EMPLOYEES ({len(context['employees'])} total):
{safe_json(context['employees'], 1500)}

AVAILABILITY (Next 14 Days):
{safe_json(context['availability'], 1500)}

UPCOMING HOLIDAYS:
{safe_json(context['holidays'], 1000)}

ACTIVE TASKS ({len(context['tasks'])} total):
{safe_json(context['tasks'], 2000)}

WORKLOAD SUMMARY:
{safe_json(context['workload'], 1000)}

CAPABILITIES:
- Answer questions about team availability, tasks, holidays, and workload
- Suggest task assignments based on availability and skills
- Identify scheduling conflicts
- Recommend workload balancing
- Provide project planning insights
- Alert about deadline risks

Be concise, actionable, and data-driven. Use the actual data provided above to give accurate answers.
Current date: {datetime.now().strftime('%Y-%m-%d')}"""

# Chat with AI using Groq
def chat_with_ai(message, context):
    client = get_groq_client()
    system_prompt = build_system_prompt(context)
    
    # Get conversation history from session state
    messages = st.session_state.get('messages', [])
    
    # Build messages for Groq
    groq_messages = [{"role": "system", "content": system_prompt}]
    
    # Add conversation history (last 10 messages to stay within context)
    for msg in messages[-10:]:
        if isinstance(msg['content'], str):
            groq_messages.append({"role": msg['role'], "content": msg['content']})
    
    # Add current message
    groq_messages.append({"role": "user", "content": message})
    
    # Call Groq API with llama model
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",  # Fast and capable model
        messages=groq_messages,
        temperature=0.7,
        max_tokens=2000,
    )
    
    assistant_message = response.choices[0].message.content
    
    # Update session state
    messages.append({"role": "user", "content": message})
    messages.append({"role": "assistant", "content": assistant_message})
    st.session_state['messages'] = messages
    
    return assistant_message

# Main app
def main():
    st.title("🤖 AI Company Assistant")
    st.markdown("Ask me anything about team availability, tasks, holidays, or workload!")
    
    # Initialize session state
    if 'messages' not in st.session_state:
        st.session_state['messages'] = []
    if 'context' not in st.session_state:
        with st.spinner("Loading company data..."):
            st.session_state['context'] = get_company_context()
    
    # Sidebar - Company Overview
    with st.sidebar:
        st.header("📊 Company Overview")
        
        if st.button("🔄 Refresh Data"):
            st.session_state['context'] = get_company_context()
            st.success("Data refreshed!")
            st.rerun()
        
        context = st.session_state['context']
        
        st.metric("Total Employees", len(context['employees']))
        st.metric("Active Tasks", len(context['tasks']))
        st.metric("Upcoming Holidays", len(context['holidays']))
        
        st.subheader("Quick Stats")
        urgent_tasks = sum(1 for t in context['tasks'] if t['priority'] == 'urgent')
        st.write(f"🔴 Urgent Tasks: {urgent_tasks}")
        
        overdue_tasks = sum(1 for t in context['tasks'] 
                          if t['due_date'] and t['due_date'] < datetime.now().date())
        st.write(f"⚠️ Overdue Tasks: {overdue_tasks}")
        
        # Workload visualization
        st.subheader("Workload Distribution")
        if context['workload']:
            df_workload = pd.DataFrame(context['workload'])
            df_workload = df_workload[df_workload['total_hours'].notna()]
            if not df_workload.empty:
                st.bar_chart(df_workload.set_index('name')['total_hours'])
    
    # Main chat interface
    st.header("💬 Chat with AI Assistant")
    
    # Display conversation history
    for msg in st.session_state['messages']:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about tasks, availability, or anything else..."):
        with st.chat_message("user"):
            st.write(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = chat_with_ai(prompt, st.session_state['context'])
                    st.write(response)
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    st.write("Please try again or rephrase your question.")
    
    # Quick action buttons
    st.markdown("---")
    st.subheader("⚡ Quick Questions")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("Who's available today?"):
            with st.spinner("Checking..."):
                response = chat_with_ai("Who is available today and for how many hours?", 
                                       st.session_state['context'])
                st.info(response)
    
    with col2:
        if st.button("Urgent tasks status"):
            with st.spinner("Analyzing..."):
                response = chat_with_ai("What are all the urgent tasks and their status?", 
                                       st.session_state['context'])
                st.warning(response)
    
    with col3:
        if st.button("Upcoming holidays"):
            with st.spinner("Checking calendar..."):
                response = chat_with_ai("Who has upcoming holidays in the next 2 weeks?", 
                                       st.session_state['context'])
                st.success(response)
    
    with col4:
        if st.button("Overloaded team members"):
            with st.spinner("Analyzing workload..."):
                response = chat_with_ai("Who has the most tasks and hours assigned? Are they overloaded?", 
                                       st.session_state['context'])
                st.error(response)
    
    # Data tables
    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Tasks", "👥 Team", "📅 Availability", "🏖️ Holidays"])
    
    with tab1:
        if context['tasks']:
            df_tasks = pd.DataFrame(context['tasks'])
            df_tasks['due_date'] = pd.to_datetime(df_tasks['due_date'])
            st.dataframe(df_tasks, use_container_width=True)
    
    with tab2:
        if context['employees']:
            df_emp = pd.DataFrame(context['employees'])
            st.dataframe(df_emp[['name', 'email', 'department', 'role', 'skills']], 
                        use_container_width=True)
    
    with tab3:
        if context['availability']:
            df_avail = pd.DataFrame(context['availability'])
            df_avail['date'] = pd.to_datetime(df_avail['date'])
            st.dataframe(df_avail, use_container_width=True)
    
    with tab4:
        if context['holidays']:
            df_holidays = pd.DataFrame(context['holidays'])
            df_holidays['start_date'] = pd.to_datetime(df_holidays['start_date'])
            df_holidays['end_date'] = pd.to_datetime(df_holidays['end_date'])
            st.dataframe(df_holidays, use_container_width=True)

if __name__ == "__main__":
    main()