from datetime import datetime
import json

class SimplePFM:
    def __init__(self):
        self.transactions = []
    
    def add_expense(self, amount, category, note=""):
        self.transactions.append({
            "type": "هزینه",
            "amount": amount,
            "category": category,
            "note": note,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M")
        })
        print(f"✅ هزینه ثبت شد: {amount:,} تومان - {category}")
    
    def show_summary(self):
        total = sum(t['amount'] for t in self.transactions)
        print(f"\n📊 مجموع هزینه‌ها: {total:,} تومان")
        print(f"🔢 تعداد تراکنش‌ها: {len(self.transactions)}")

# تست
pfm = SimplePFM()
pfm.add_expense(150000, "خوراکی", "خرید سوپرمارکت")
pfm.add_expense(50000, "حمل‌ونقل", "تاکسی")
pfm.show_summary()