import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import json
import random

class AnalyticsGenerator:
    def _init_(self):
        self.setup_style()
        
    def setup_style(self):
        # safer dark style (no hacks that break things)
        plt.style.use('dark_background')
        plt.rcParams.update({
            'figure.facecolor': '#1e1e2e',
            'axes.facecolor': '#16213e',
            'text.color': 'white',
            'axes.labelcolor': 'white',
            'xtick.color': 'white',
            'ytick.color': 'white'
        })
        
    def generate_realistic_data(self):
        # Generate focus data for 7 days → 24 points per day
        days = 7
        hours_per_day = 24
        
        np.random.seed(42)
        base_focus = 35  # more realistic
            
        focus_data = []
        for day in range(days):
            for hour in range(hours_per_day):
                if 9 <= hour < 17:
                    val = np.random.normal(base_focus + 15, 10)
                else:
                    val = np.random.normal(base_focus - 5, 7)
                val = max(0, min(60, val))  # max 60 min per hour
                focus_data.append(val)

        # App usage distribution
        apps = ['VS Code', 'Chrome', 'Terminal', 'Slack', 'Spotify', 'Other']
        app_weights = [0.35, 0.25, 0.15, 0.10, 0.10, 0.05]
        total_time = 2000

        app_usage = {app: int(total_time * w) for app, w in zip(apps, app_weights)}

        # Hourly focus % pattern
        hours = list(range(24))
        hourly_focus = []
        for h in hours:
            baseline = 50
            variation = 30 * np.sin((h - 6) * np.pi / 12)
            score = baseline + variation + np.random.normal(0, 4)
            score = max(0, min(100, score))
            hourly_focus.append(score)

        # Task category distribution (simple random split)
        tasks = ['Coding', 'Research', 'Meetings', 'Documentation', 'Testing', 'Design']
        task_time = {}
        remaining = 1800
        for i, t in enumerate(tasks):
            if i == len(tasks) - 1:
                task_time[t] = remaining
            else:
                val = random.randint(100, 350)
                task_time[t] = val
                remaining -= val

        return {
            'focus_time': focus_data,
            'app_usage': app_usage,
            'hourly_focus': hourly_focus,
            'task_categories': task_time
        }

    def calculate_summary_stats(self, data):
        focus_data = data['focus_time']

        total_focus_minutes = np.sum(focus_data)
        total_focus_hours = total_focus_minutes / 60

        total_minutes = len(focus_data)  # FIXED: each entry = 1 hour with X focus minutes
        focus_percentage = (total_focus_minutes / (total_minutes * 60)) * 100

        total_work_minutes = sum(data['app_usage'].values())
        total_work_hours = total_work_minutes / 60

        # Clean scoring method (no fake ML)
        consistency_score = max(0, 100 - (np.std(focus_data) * 2))
        focus_score = focus_percentage
        diversity_score = len(data['app_usage']) * 8

        productivity_score = int(
            0.45 * focus_score +
            0.35 * consistency_score +
            0.20 * diversity_score
        )

        return {
            'total_focus_time': f"{int(total_focus_hours)}h {int((total_focus_hours % 1) * 60)}m",
            'focus_percentage': round(focus_percentage, 1),
            'total_work_time': f"{int(total_work_hours)}h {int((total_work_hours % 1) * 60)}m",
            'productivity_score': productivity_score
        }

    def create_focus_time_chart(self, data):
        fig, ax = plt.subplots(figsize=(10, 5))

        sampled = data[::4]
        ax.plot(sampled, linewidth=1.8, marker='o')

        ax.set_title("Focus Time Distribution (Hourly)")
        ax.set_xlabel("Time Index")
        ax.set_ylabel("Minutes Focused")

        return self.fig_to_base64(fig)

    def create_app_usage_chart(self, data):
        fig, ax = plt.subplots(figsize=(8, 6))

        apps = list(data.keys())
        usage = list(data.values())

        ax.pie(usage, labels=apps, autopct="%1.1f%%", startangle=90)

        ax.set_title("App Usage Breakdown")

        return self.fig_to_base64(fig)

    def create_hourly_focus_chart(self, data):
        fig, ax = plt.subplots(figsize=(10, 5))

        hours = list(range(24))
        x = np.array(hours)
        y = np.array(data)

        coeffs = np.polyfit(x, y, 1)
        trend = np.polyval(coeffs, x)

        ax.bar(hours, y, alpha=0.7)
        ax.plot(hours, trend, linewidth=2, linestyle='--', label='Trend')

        ax.set_title("Focus Percentage by Hour")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Focus %")
        ax.legend()

        return self.fig_to_base64(fig)

    def create_task_category_chart(self, data):
        fig, ax = plt.subplots(figsize=(8, 6))

        tasks = list(data.keys())
        times = list(data.values())

        ax.pie(times, labels=tasks, autopct="%1.1f%%", startangle=90)
        ax.set_title("Task Category Distribution")

        return self.fig_to_base64(fig)

    def fig_to_base64(self, fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode()
        plt.close(fig)
        return encoded

    def generate_all_analytics(self):
        data = self.generate_realistic_data()
        summary = self.calculate_summary_stats(data)

        charts = {
            "focus_time": self.create_focus_time_chart(data['focus_time']),
            "app_usage": self.create_app_usage_chart(data['app_usage']),
            "hourly_focus": self.create_hourly_focus_chart(data['hourly_focus']),
            "task_category": self.create_task_category_chart(data['task_categories'])
        }

        chart_data = {
            'focus_time': {
                'labels': [f"Day {d+1}" for d in range(7)],
                'values': [np.mean(data['focus_time'][d*24:(d+1)*24]) for d in range(7)]
            },
            'app_usage': {
                'labels': list(data['app_usage'].keys()),
                'values': list(data['app_usage'].values())
            },
            'hourly_focus': {
                'labels': [f"{h}:00" for h in range(24)],
                'values': data['hourly_focus']
            },
            'task_category': {
                'labels': list(data['task_categories'].keys()),
                'values': list(data['task_categories'].values())
            }
        }

        return {
            'summary': summary,
            'charts': charts,
            'chart_data': chart_data
        }


if _name_ == "_main_":
    generator = AnalyticsGenerator()
    analytics = generator.generate_all_analytics()
    print(json.dumps(analytics, indent=2))