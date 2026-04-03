import os
from dotenv import load_dotenv
import streamlit as st
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
import PyPDF2

os.environ["HUGGINGFACEHUB_API_TOKEN"] = st.secrets["HUGGINGFACEHUB_API_TOKEN"]
# -------- MODEL --------
model = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V3",  
    temperature=0.2)
deepseek_model = ChatHuggingFace(llm=model)

st.set_page_config(page_title="Amazon Support Chatbot", layout="centered")
st.title("Amazon Customer Support Chatbot")

uploaded_file = st.file_uploader("Upload policy file", type=["pdf", "txt"])
user_input = st.text_input("Enter query")

if st.button("Submit"):

    if uploaded_file is None or user_input.strip() == "":
        st.warning("Please upload policy and enter query")

    else:
        with st.spinner("Processing..."):

            # -------- DOCUMENT LOADER --------
            policy_text = ""

            if uploaded_file.type == "application/pdf":
                reader = PyPDF2.PdfReader(uploaded_file)
                for page in reader.pages:
                    if page.extract_text():
                        policy_text += page.extract_text()
            else:
                policy_text = uploaded_file.read().decode("utf-8")

            generate_prompt = """
You are a policy-based reasoning AI.

Generate 3 different reasoning approaches using ONLY the policy.

Query: {user_input}
Policy: {policy_text}

Output:
Approach 1: ...
Approach 2: ...
Approach 3: ...
"""

            gen_prompt = PromptTemplate(
                template=generate_prompt,
                input_variables=["user_input", "policy_text"]
            )

            gen_chain = gen_prompt | deepseek_model

            graph_approaches = gen_chain.invoke({
                "user_input": user_input,
                "policy_text": policy_text}).content

        
            evaluation_prompt = """
Evaluate the approaches and pick the best two.

Query: {user_input}
Policy: {policy_text}
Approaches: {approaches}

Output:
Best two approaches:
1. ...
2. ...
"""

            eval_prompt = PromptTemplate(
                template=evaluation_prompt,
                input_variables=["user_input", "policy_text", "approaches"]
            )

            eval_chain = eval_prompt | deepseek_model

            graph_evaluation = eval_chain.invoke({
                "user_input": user_input,
                "policy_text": policy_text,
                "approaches": graph_approaches
            }).content

            merge_prompt = """
Combine the best two approaches into one final reasoning.

Query: {user_input}
Policy: {policy_text}
Approaches: {approaches}

Output:
Merged Reasoning: ...
Decision: Allowed / Not allowed / Insufficient policy information
"""

            merge_prompt_template = PromptTemplate(
                template=merge_prompt,
                input_variables=["user_input", "policy_text", "approaches"]
            )

            merge_chain = merge_prompt_template | deepseek_model

            merged_output = merge_chain.invoke({
                "user_input": user_input,
                "policy_text": policy_text,
                "approaches": graph_evaluation
            }).content

            final_prompt = """
Convert the reasoning into final answer.

Output format:
Answer: ...
Reason: ...
Confidence: high/medium/low

Input:
{merged_output}
"""

            final_prompt_template = PromptTemplate(
                template=final_prompt,
                input_variables=["merged_output"]
            )

            final_chain = final_prompt_template | deepseek_model

            final_response = final_chain.invoke({
                "merged_output": merged_output
            }).content

            # -------- OUTPUT --------
            st.success("Answer Generated")

            st.markdown("### Final Answer")
            st.write(final_response)
