import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class AdvancedPFM:
    def __init__(self):
        self.transactions = []
        self.budget = {}
        self.predictions = {}
        self.label_encoders = {}
        self.models = {
            'expense': RandomForestRegressor(n_estimators=100, random_state=42),
            'income': RandomForestRegressor(n_estimators=100, random_state=42)
        }
        
    def add_transaction(self, amount, category, trans_type="expense", description="", date=None):
        """اضافه کردن تراکنش با جزئیات کامل"""
        if date is None:
            date = datetime.now()
        elif isinstance(date, str):
            date = datetime.strptime(date, "%Y-%m-%d")
        
        transaction = {
            "amount": float(amount),
            "category": category,
            "type": trans_type,
            "description": description,
            "date": date.strftime("%Y-%m-%d"),
            "day_of_week": date.weekday(),
            "day_of_month": date.day,
            "month": date.month,
            "year": date.year,
            "timestamp": date.timestamp()
        }
        
        self.transactions.append(transaction)
        emoji = "💸" if trans_type == "expense" else "💰"
        print(f"{emoji} ثبت شد: {amount:,.0f} تومان - {category} ({date.strftime('%Y-%m-%d')})")
        
        return transaction
    
    def set_budget(self, category, monthly_amount):
        """تنظیم بودجه ماهانه"""
        self.budget[category] = float(monthly_amount)
        print(f"📋 بودجه {category}: {monthly_amount:,.0f} تومان/ماه")
    
    def prepare_data_for_ml(self):
        """آماده‌سازی داده برای مدل یادگیری ماشین"""
        if len(self.transactions) < 10:
            print("⚠️ حداقل 10 تراکنش برای آموزش مدل نیاز است")
            return None
        
        df = pd.DataFrame(self.transactions)
        
        # Feature Engineering
        df['date'] = pd.to_datetime(df['date'])
        df['days_since_start'] = (df['date'] - df['date'].min()).dt.days
        
        # Encoding categorical variables
        if 'category' not in self.label_encoders:
            self.label_encoders['category'] = LabelEncoder()
            df['category_encoded'] = self.label_encoders['category'].fit_transform(df['category'])
        else:
            df['category_encoded'] = self.label_encoders['category'].transform(df['category'])
        
        return df
    
    def train_prediction_model(self):
        """آموزش مدل پیش‌بینی"""
        df = self.prepare_data_for_ml()
        
        if df is None:
            return False
        
        print("\n🤖 شروع آموزش مدل...")
        
        # آموزش مدل برای هزینه‌ها
        expense_df = df[df['type'] == 'expense'].copy()
        if len(expense_df) >= 5:
            X_expense = expense_df[['day_of_week', 'day_of_month', 'month', 'category_encoded', 'days_since_start']]
            y_expense = expense_df['amount']
            self.models['expense'].fit(X_expense, y_expense)
            print("✅ مدل پیش‌بینی هزینه آموزش داده شد")
        
        # آموزش مدل برای درآمدها
        income_df = df[df['type'] == 'income'].copy()
        if len(income_df) >= 5:
            X_income = income_df[['day_of_week', 'day_of_month', 'month', 'category_encoded', 'days_since_start']]
            y_income = income_df['amount']
            self.models['income'].fit(X_income, y_income)
            print("✅ مدل پیش‌بینی درآمد آموزش داده شد")
        
        return True
    
    def predict_next_month(self):
        """پیش‌بینی هزینه و درآمد ماه آینده"""
        df = self.prepare_data_for_ml()
        
        if df is None:
            return None
        
        # تاریخ شروع ماه آینده
        today = datetime.now()
        next_month_start = (today.replace(day=1) + timedelta(days=32)).replace(day=1)
        
        predictions = {
            'expenses_by_category': {},
            'income_by_category': {},
            'total_expense': 0,
            'total_income': 0,
            'net_balance': 0
        }
        
        # محاسبه میانگین تراکنش‌های هر دسته
        df['date'] = pd.to_datetime(df['date'])
        last_3_months = df[df['date'] >= (today - timedelta(days=90))]
        
        # پیش‌بینی هزینه‌ها
        expense_categories = df[df['type'] == 'expense']['category'].unique()
        for category in expense_categories:
            cat_expenses = last_3_months[
                (last_3_months['type'] == 'expense') & 
                (last_3_months['category'] == category)
            ]
            
            if len(cat_expenses) > 0:
                avg_amount = cat_expenses['amount'].mean()
                frequency = len(cat_expenses) / 3  # تعداد در ماه
                predicted = avg_amount * frequency
                predictions['expenses_by_category'][category] = predicted
                predictions['total_expense'] += predicted
        
        # پیش‌بینی درآمدها
        income_categories = df[df['type'] == 'income']['category'].unique()
        for category in income_categories:
            cat_income = last_3_months[
                (last_3_months['type'] == 'income') & 
                (last_3_months['category'] == category)
            ]
            
            if len(cat_income) > 0:
                avg_amount = cat_income['amount'].mean()
                frequency = len(cat_income) / 3
                predicted = avg_amount * frequency
                predictions['income_by_category'][category] = predicted
                predictions['total_income'] += predicted
        
        predictions['net_balance'] = predictions['total_income'] - predictions['total_expense']
        predictions['month'] = next_month_start.strftime("%Y-%m")
        
        self.predictions = predictions
        return predictions
    
    def show_predictions(self):
        """نمایش پیش‌بینی‌ها"""
        if not self.predictions:
            print("❌ ابتدا باید مدل آموزش داده شود")
            return
        
        print("\n" + "="*60)
        print(f"📊 پیش‌بینی مالی برای {self.predictions['month']}")
        print("="*60)
        
        print("\n💸 پیش‌بینی هزینه‌ها:")
        print("-" * 60)
        for category, amount in self.predictions['expenses_by_category'].items():
            budget = self.budget.get(category, 0)
            if budget > 0:
                percent = (amount / budget) * 100
                status = "✅" if amount <= budget else "⚠️"
                print(f"{status} {category:20s}: {amount:>12,.0f} تومان ({percent:.0f}% از بودجه)")
            else:
                print(f"   {category:20s}: {amount:>12,.0f} تومان")
        
        print(f"\n{'مجموع هزینه‌ها':20s}: {self.predictions['total_expense']:>12,.0f} تومان")
        
        print("\n💰 پیش‌بینی درآمدها:")
        print("-" * 60)
        for category, amount in self.predictions['income_by_category'].items():
            print(f"   {category:20s}: {amount:>12,.0f} تومان")
        
        print(f"\n{'مجموع درآمدها':20s}: {self.predictions['total_income']:>12,.0f} تومان")
        
        print("\n" + "="*60)
        balance = self.predictions['net_balance']
        status = "📈" if balance > 0 else "📉"
        print(f"{status} {'خالص (درآمد - هزینه)':20s}: {balance:>12,.0f} تومان")
        print("="*60)
    
    def analyze_spending_patterns(self):
        """تحلیل الگوهای هزینه"""
        df = self.prepare_data_for_ml()
        
        if df is None:
            return
        
        print("\n" + "="*60)
        print("🔍 تحلیل الگوهای هزینه")
        print("="*60)
        
        expenses = df[df['type'] == 'expense'].copy()
        
        # تحلیل بر اساس روز هفته
        print("\n📅 هزینه بر اساس روز هفته:")
        days = ['دوشنبه', 'سه‌شنبه', 'چهارشنبه', 'پنج‌شنبه', 'جمعه', 'شنبه', 'یکشنبه']
        for day_num in range(7):
            day_expenses = expenses[expenses['day_of_week'] == day_num]['amount'].sum()
            if day_expenses > 0:
                print(f"   {days[day_num]:12s}: {day_expenses:>12,.0f} تومان")
        
        # تحلیل بر اساس دسته
        print("\n📊 بیشترین هزینه‌ها بر اساس دسته:")
        category_spending = expenses.groupby('category')['amount'].agg(['sum', 'mean', 'count'])
        category_spending = category_spending.sort_values('sum', ascending=False)
        
        for category, row in category_spending.iterrows():
            print(f"   {category:20s}: {row['sum']:>12,.0f} تومان (میانگین: {row['mean']:>10,.0f}, تعداد: {int(row['count'])})")
        
        # هشدارها
        print("\n⚠️ هشدارها و توصیه‌ها:")
        for category, spent in self.predictions.get('expenses_by_category', {}).items():
            budget = self.budget.get(category, 0)
            if budget > 0 and spent > budget:
                excess = spent - budget
                print(f"   • {category}: پیش‌بینی بیش از بودجه ({excess:,.0f} تومان)")
    
    def generate_financial_advice(self):
        """تولید مشاوره مالی هوشمند"""
        if not self.predictions:
            print("❌ ابتدا پیش‌بینی را اجرا کنید")
            return
        
        print("\n" + "="*60)
        print("💡 مشاوره مالی هوشمند")
        print("="*60)
        
        advice = []
        
        # بررسی بودجه
        for category, predicted in self.predictions['expenses_by_category'].items():
            budget = self.budget.get(category, 0)
            if budget > 0:
                if predicted > budget * 1.1:
                    advice.append(f"🔴 {category}: هزینه شما {((predicted/budget - 1) * 100):.0f}% بیش از بودجه است. توصیه می‌شود هزینه‌ها را کاهش دهید.")
                elif predicted > budget * 0.9:
                    advice.append(f"🟡 {category}: نزدیک به سقف بودجه هستید. دقت بیشتری داشته باشید.")
                else:
                    advice.append(f"🟢 {category}: در بودجه هستید. عالی!")
        
        # بررسی موجودی
        if self.predictions['net_balance'] < 0:
            advice.append(f"⚠️ موجودی منفی: هزینه‌های شما {abs(self.predictions['net_balance']):,.0f} تومان بیشتر از درآمد است!")
        elif self.predictions['net_balance'] > 0:
            savings_rate = (self.predictions['net_balance'] / self.predictions['total_income']) * 100
            if savings_rate > 20:
                advice.append(f"🎉 عالی! شما {savings_rate:.0f}% از درآمد را پس‌انداز می‌کنید.")
            else:
                advice.append(f"💪 پس‌انداز {savings_rate:.0f}%: سعی کنید به 20% برسید.")
        
        for i, item in enumerate(advice, 1):
            print(f"\n{i}. {item}")
    
    def save_data(self, filename="pfm_advanced.json"):
        """ذخیره تمام داده‌ها"""
        data = {
            "transactions": self.transactions,
            "budget": self.budget,
            "predictions": self.predictions,
            "last_update": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 داده‌ها ذخیره شد: {filename}")
    
    def load_data(self, filename="pfm_advanced.json"):
        """بارگذاری داده‌ها"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.transactions = data.get("transactions", [])
            self.budget = data.get("budget", {})
            self.predictions = data.get("predictions", {})
            
            print(f"📂 داده‌ها بارگذاری شد: {filename}")
            print(f"   تعداد تراکنش‌ها: {len(self.transactions)}")
        except FileNotFoundError:
            print("⚠️ فایل یافت نشد. شروع با داده‌های خالی.")


# ==================== مثال استفاده ====================
if __name__ == "__main__":
    print("🚀 سیستم پیشرفته مدیریت مالی با هوش مصنوعی")
    print("="*60)
    
    # ایجاد سیستم
    pfm = AdvancedPFM()
    
    # تنظیم بودجه‌ها
    print("\n1️⃣ تنظیم بودجه‌های ماهانه:")
    pfm.set_budget("خوراکی", 5000000)
    pfm.set_budget("حمل‌ونقل", 2000000)
    pfm.set_budget("سرگرمی", 1500000)
    pfm.set_budget("قبض", 1000000)
    
    # اضافه کردن تراکنش‌های نمونه (3 ماه گذشته)
    print("\n2️⃣ اضافه کردن تراکنش‌های نمونه...")
    
    # ماه اول
    pfm.add_transaction(3000000, "حقوق", "income", "حقوق ماهانه", "2024-08-01")
    pfm.add_transaction(400000, "خوراکی", "expense", "خرید ماهانه", "2024-08-05")
    pfm.add_transaction(300000, "حمل‌ونقل", "expense", "بنزین و تاکسی", "2024-08-10")
    pfm.add_transaction(200000, "سرگرمی", "expense", "رستوران", "2024-08-15")
    pfm.add_transaction(150000, "قبض", "expense", "برق و گاز", "2024-08-20")
    
    # ماه دوم
    pfm.add_transaction(3200000, "حقوق", "income", "حقوق + پاداش", "2024-09-01")
    pfm.add_transaction(450000, "خوراکی", "expense", "خرید ماهانه", "2024-09-05")
    pfm.add_transaction(280000, "حمل‌ونقل", "expense", "بنزین", "2024-09-12")
    pfm.add_transaction(350000, "سرگرمی", "expense", "سینما و کافه", "2024-09-18")
    pfm.add_transaction(180000, "قبض", "expense", "برق و آب", "2024-09-25")
    pfm.add_transaction(500000, "پروژه", "income", "پروژه جانبی", "2024-09-28")
    
    # ماه سوم
    pfm.add_transaction(3000000, "حقوق", "income", "حقوق", "2024-10-01")
    pfm.add_transaction(500000, "خوراکی", "expense", "خرید ماهانه", "2024-10-06")
    pfm.add_transaction(320000, "حمل‌ونقل", "expense", "بنزین و متفرقه", "2024-10-11")
    pfm.add_transaction(250000, "سرگرمی", "expense", "تفریح", "2024-10-16")
    pfm.add_transaction(200000, "قبض", "expense", "قبوض", "2024-10-22")
    
    print(f"\n✅ {len(pfm.transactions)} تراکنش ثبت شد")
    
    # آموزش مدل
    print("\n3️⃣ آموزش مدل پیش‌بینی...")
    pfm.train_prediction_model()
    
    # پیش‌بینی ماه آینده
    print("\n4️⃣ پیش‌بینی ماه آینده...")
    pfm.predict_next_month()
    pfm.show_predictions()
    
    # تحلیل الگوها
    pfm.analyze_spending_patterns()
    
    # مشاوره مالی
    pfm.generate_financial_advice()
    
    # ذخیره داده‌ها
    pfm.save_data()
    
    print("\n" + "="*60)
    print("✅ اجرای کامل سیستم پایان یافت!")
    print("="*60)