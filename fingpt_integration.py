# fingpt_integration.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class FinGPTAdvisor:
    def __init__(self):
        # بارگذاری مدل FinGPT
        model_name = "FinGPT/fingpt-forecaster"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
    
    def get_advice(self, financial_data):
        prompt = f"""
        بر اساس داده‌های مالی زیر، مشاوره بده:
        - مجموع هزینه: {financial_data['total_expense']}
        - مجموع درآمد: {financial_data['total_income']}
        - موجودی: {financial_data['balance']}
        
        مشاوره:
        """
        
        inputs = self.tokenizer(prompt, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_length=200)
        advice = self.tokenizer.decode(outputs[0])
        
        return advice