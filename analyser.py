#!/usr/bin/env python3
"""
WhatsApp Chat Analyzer - Behavior Analytics Tool

Generates professional analytics from WhatsApp chat exports including:
- Response time distributions and patterns
- Conversation dynamics and asymmetry detection
- Message volume and activity patterns
- Emoji usage and sentiment indicators
- Conversation imbalance score (for 2-person chats)

Conversation Imbalance Score interpretation:
  0-20:   Balanced
  20-40:  Slight imbalance
  40-60:  Clear imbalance
  60-80:  Strong imbalance
  80-100: One-sided / chasing

Dependencies:
- Required: pandas, matplotlib, seaborn, numpy
- Optional: emoji (for accurate emoji detection)
  Install with: pip install emoji

Note: Without the 'emoji' library, emoji detection uses a fallback regex method
that splits consecutive emojis but may not handle compound emojis (e.g., 👨‍👩‍👧‍👦)
correctly. For best results, install the emoji library.
"""
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import numpy as np
import argparse
import os

try:
    import emoji
    EMOJI_AVAILABLE = True
except ImportError:
    EMOJI_AVAILABLE = False
    print("⚠️  Warning: 'emoji' library not installed. Emoji detection will be less accurate.")
    print("   Install with: pip install emoji")
    print("   Continuing with fallback regex method...\n")

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class WhatsAppAnalyzer:
    # Configuration
    CONVERSATION_GAP_HOURS = 4
    
    def __init__(self, filepath, output_dir='output'):
        self.filepath = filepath
        self.messages = []
        self.df = None
        self.output_dir = output_dir
        
        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)
    
    def format_duration(self, minutes):
        """Convert minutes to human-readable format (hours if >= 60)"""
        if minutes >= 60:
            return f"{minutes/60:.1f} h"
        return f"{minutes:.1f} min"
    
    def extract_emojis(self, text):
        """
        Extract individual emojis from text.
        Uses emoji library if available, otherwise falls back to regex.
        """
        if EMOJI_AVAILABLE:
            # Use emoji library for accurate detection
            return [item['emoji'] for item in emoji.emoji_list(text)]
        else:
            # Fallback: Use regex but split each match into individual characters
            # This is imperfect (breaks compound emojis) but better than grouping
            emoji_pattern = re.compile(
                "[" 
                u"\U0001F600-\U0001F64F"
                u"\U0001F300-\U0001F5FF"
                u"\U0001F680-\U0001F6FF"
                u"\U0001F1E0-\U0001F1FF"
                u"\U00002702-\U000027B0"
                u"\U000024C2-\U0001F251"
                "]+",
                flags=re.UNICODE
            )
            matches = emoji_pattern.findall(text)
            # Split grouped emojis into individual characters
            result = []
            for match in matches:
                result.extend(list(match))
            return result
        
    def parse_chat(self):
        """Parse WhatsApp chat export file (robust, multi-format)"""

        message_pattern = re.compile(
            r"""
            ^(?:\[)?                                  # optional [
            (?P<date>\d{1,2}/\d{1,2}/\d{2,4})          # date
            ,?\s+
            (?P<time>\d{1,2}:\d{2}(?::\d{2})?)         # time (with optional seconds)
            \s*(?P<ampm>AM|PM|am|pm)?                  # optional AM/PM
            (?:\])?                                   # optional ]
            \s*[-–]\s*
            (?P<sender>[^:]+):\s*
            (?P<message>.*)
            """,
            re.VERBOSE
        )

        with open(self.filepath, 'r', encoding='utf-8') as file:
            for line in file:
                line = line.strip()
                match = message_pattern.match(line)
                if not match:
                    continue

                date = match.group('date')
                time = match.group('time')
                ampm = match.group('ampm') or ''
                sender = match.group('sender').strip()
                message = match.group('message').strip()

                timestamp = None
                datetime_candidates = [
                    '%d/%m/%Y %H:%M:%S',
                    '%d/%m/%Y %H:%M',
                    '%m/%d/%Y %H:%M:%S',
                    '%m/%d/%Y %H:%M',
                    '%d/%m/%y %H:%M',
                    '%m/%d/%y %H:%M',
                    '%d/%m/%Y %I:%M %p',
                    '%m/%d/%Y %I:%M %p',
                    '%d/%m/%y %I:%M %p',
                    '%m/%d/%y %I:%M %p',
                ]

                for fmt in datetime_candidates:
                    try:
                        timestamp = datetime.strptime(
                            f"{date} {time} {ampm}".strip(), fmt
                        )
                        break
                    except ValueError:
                        continue

                if timestamp:
                    self.messages.append({
                        'timestamp': timestamp,
                        'sender': sender,
                        'message': message
                    })

        if not self.messages:
            raise ValueError(
                "No messages parsed. Unsupported WhatsApp export format."
            )

        self.df = (
            pd.DataFrame(self.messages)
            .sort_values('timestamp')
            .reset_index(drop=True)
        )

        print(
            f"✓ Parsed {len(self.df)} messages from "
            f"{self.df['sender'].nunique()} participants"
        )


        
    def calculate_response_times(self):
        """Calculate response times between messages"""
        response_times = []
        
        for i in range(1, len(self.df)):
            prev_sender = self.df.iloc[i-1]['sender']
            curr_sender = self.df.iloc[i]['sender']
            
            # Only count if different person responds
            if prev_sender != curr_sender:
                time_diff = (self.df.iloc[i]['timestamp'] - 
                           self.df.iloc[i-1]['timestamp']).total_seconds() / 60
                
                # Filter out unreasonably long gaps (> 24 hours)
                if 0 < time_diff < 1440:
                    response_times.append({
                        'responder': curr_sender,
                        'response_time_minutes': time_diff
                    })
        
        return pd.DataFrame(response_times)
    
    def plot_response_time_percentiles(self):
        """Plot P50, P90, P95, P99 response times"""
        rt_df = self.calculate_response_times()
        
        if rt_df.empty:
            print("⚠ No response time data available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Overall percentiles
        percentiles = [50, 90, 95, 99]
        values = [np.percentile(rt_df['response_time_minutes'], p) for p in percentiles]
        
        colors = ['#2ecc71', '#f39c12', '#e74c3c', '#c0392b']
        bars = ax1.bar([f'P{p}' for p in percentiles], values, color=colors, alpha=0.7)
        ax1.set_ylabel('Response Time (minutes)')
        ax1.set_title('Response Time Distribution (P99 = Worst-Case)', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars with formatted duration
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    self.format_duration(val),
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Per person percentiles
        for sender in rt_df['responder'].unique():
            sender_data = rt_df[rt_df['responder'] == sender]['response_time_minutes']
            if len(sender_data) > 5:  # Only if enough data points
                p50 = np.percentile(sender_data, 50)
                p90 = np.percentile(sender_data, 90)
                ax2.scatter(p50, p90, s=200, alpha=0.6, label=sender[:20])
        
        ax2.set_xlabel('P50 Response Time (minutes)')
        ax2.set_ylabel('P90 Response Time (minutes)')
        ax2.set_title('Response Time by Person', fontsize=14, fontweight='bold')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '01_response_time_percentiles.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated response time percentiles chart")
    
    def plot_response_time_heatmap(self):
        """Plot response time by hour of day"""
        rt_df = self.calculate_response_times()
        
        if rt_df.empty:
            return
        
        # Cap outliers at 180 minutes (3 hours)
        rt_df['response_time_minutes'] = rt_df['response_time_minutes'].clip(upper=180)
        
        # Use log scale for more honest visual representation
        rt_df['response_time_log'] = np.log1p(rt_df['response_time_minutes'])
        
        # Merge with timestamps
        rt_df = rt_df.join(self.df[['timestamp']].iloc[1:].reset_index(drop=True))
        rt_df['hour'] = rt_df['timestamp'].dt.hour
        rt_df['day_of_week'] = rt_df['timestamp'].dt.dayofweek
        
        # Create heatmap data using log scale
        heatmap_data = rt_df.groupby(['day_of_week', 'hour'])['response_time_log'].median().unstack(fill_value=0)
        
        # Ensure all 7 days exist to prevent label misalignment
        heatmap_data = heatmap_data.reindex(range(7))
        
        # Replace zeros with NaN to clean the chart
        heatmap_data = heatmap_data.replace(0, np.nan)
        
        plt.figure(figsize=(14, 6))
        sns.heatmap(
            heatmap_data, 
            cmap='RdYlGn_r', 
            annot=False,
            linewidths=0.5,
            linecolor='white',
            cbar_kws={'label': 'Median Response Time (log-scaled minutes)'}
        )
        plt.xlabel('Hour of Day')
        plt.ylabel('Day of Week')
        plt.yticks(ticks=range(7), labels=['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], rotation=0)
        plt.title('Overall Response Rhythm (All Participants)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '02_response_time_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated response time heatmap")
    
    def plot_message_volume(self):
        """Plot message volume over time"""
        self.df['date'] = self.df['timestamp'].dt.date
        daily_counts = self.df.groupby('date').size()
        
        plt.figure(figsize=(14, 6))
        plt.plot(daily_counts.index, daily_counts.values, linewidth=2, color='#3498db', alpha=0.7)
        plt.fill_between(daily_counts.index, daily_counts.values, alpha=0.3, color='#3498db')
        
        # Add rolling average
        rolling_avg = daily_counts.rolling(window=7, center=True).mean()
        plt.plot(rolling_avg.index, rolling_avg.values, linewidth=3, color='#e74c3c', 
                label='7-day average', linestyle='--')
        
        plt.xlabel('Date')
        plt.ylabel('Messages per Day')
        plt.title('Message Volume Over Time', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '03_message_volume.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated message volume chart")
    
    def plot_activity_patterns(self):
        """Plot activity by hour and day of week"""
        self.df['hour'] = self.df['timestamp'].dt.hour
        self.df['day_of_week'] = self.df['timestamp'].dt.dayofweek
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # By hour
        hourly = self.df.groupby('hour').size()
        colors_hour = plt.cm.viridis(hourly / hourly.max())
        ax1.bar(hourly.index, hourly.values, color=colors_hour, alpha=0.7)
        ax1.set_xlabel('Hour of Day')
        ax1.set_ylabel('Message Count')
        ax1.set_title('Activity by Hour', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_xticks(range(0, 24, 2))
        
        # By day of week
        daily = self.df.groupby('day_of_week').size()
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        colors_day = plt.cm.plasma(daily / daily.max())
        ax2.bar(range(7), daily.values, color=colors_day, alpha=0.7)
        ax2.set_xticks(range(7))
        ax2.set_xticklabels(day_names)
        ax2.set_ylabel('Message Count')
        ax2.set_title('Activity by Day of Week', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '04_activity_patterns.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated activity patterns chart")
    
    def plot_conversation_initiators(self):
        """Find who starts conversations (after gaps > configured hours)"""
        time_gap = self.df['timestamp'].diff().dt.total_seconds() / 3600
        
        # Consider a gap > CONVERSATION_GAP_HOURS as a new conversation
        conversation_starters = self.df[time_gap > self.CONVERSATION_GAP_HOURS]['sender'].value_counts()
        
        if conversation_starters.empty:
            return
        
        plt.figure(figsize=(10, 6))
        colors = plt.cm.Set3(range(len(conversation_starters)))
        bars = plt.barh(range(len(conversation_starters)), conversation_starters.values, color=colors, alpha=0.7)
        plt.yticks(range(len(conversation_starters)), 
                  [name[:30] for name in conversation_starters.index])
        plt.xlabel('Times Started Conversation')
        plt.title(f'Who Initiates Conversations? (after {self.CONVERSATION_GAP_HOURS}h+ gap)', fontsize=14, fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, conversation_starters.values)):
            plt.text(val, i, f' {val}', va='center', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '05_conversation_initiators.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated conversation initiators chart")
    
    def plot_double_text_frequency(self):
        """Analyze consecutive messages (double texting)"""
        double_texts = []
        streak = 1
        
        for i in range(1, len(self.df)):
            if self.df.iloc[i]['sender'] == self.df.iloc[i-1]['sender']:
                streak += 1
            else:
                if streak > 1:
                    # Count extra messages (effort), not just the streak itself
                    double_texts.extend([self.df.iloc[i-1]['sender']] * (streak - 1))
                streak = 1
        # Don't forget the final streak
        if streak > 1:
            double_texts.extend([self.df.iloc[-1]['sender']] * (streak - 1))
        
        if not double_texts:
            return
        
        double_text_counts = pd.Series(double_texts).value_counts()
        total_messages = self.df['sender'].value_counts()
        
        # Calculate percentage
        double_text_pct = (double_text_counts / total_messages * 100).sort_values(ascending=False)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Raw counts
        colors = plt.cm.Oranges(np.linspace(0.4, 0.9, len(double_text_counts)))
        ax1.barh(range(len(double_text_counts)), double_text_counts.values, color=colors, alpha=0.7)
        ax1.set_yticks(range(len(double_text_counts)))
        ax1.set_yticklabels([name[:20] for name in double_text_counts.index])
        ax1.set_xlabel('Double Text Count')
        ax1.set_title('Who Double Texts Most? (Raw Count)', fontsize=14, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        
        # Percentage
        colors_pct = plt.cm.Reds(np.linspace(0.4, 0.9, len(double_text_pct)))
        ax2.barh(range(len(double_text_pct)), double_text_pct.values, color=colors_pct, alpha=0.7)
        ax2.set_yticks(range(len(double_text_pct)))
        ax2.set_yticklabels([name[:20] for name in double_text_pct.index])
        ax2.set_xlabel('Double Text Rate (%)')
        ax2.set_title('Double Text Rate (as % of messages)', fontsize=14, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '06_double_text_frequency.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated double text frequency analysis")
    
    def plot_message_length_analysis(self):
        """Analyze message length patterns"""
        self.df['message_length'] = self.df['message'].str.len()
        
        # Per person average
        avg_length = self.df.groupby('sender')['message_length'].mean().sort_values(ascending=False)
        
        # Distribution
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Average length per person
        colors = plt.cm.cool(np.linspace(0.2, 0.8, len(avg_length)))
        bars = ax1.barh(range(len(avg_length)), avg_length.values, color=colors, alpha=0.7)
        ax1.set_yticks(range(len(avg_length)))
        ax1.set_yticklabels([name[:20] for name in avg_length.index])
        ax1.set_xlabel('Average Message Length (characters)')
        ax1.set_title('Who Writes Longer Messages?', fontsize=14, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        
        # Add labels
        for i, (bar, val) in enumerate(zip(bars, avg_length.values)):
            ax1.text(val, i, f' {val:.0f}', va='center', fontsize=9)
        
        # Length distribution
        ax2.hist(self.df['message_length'], bins=50, color='#9b59b6', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Message Length (characters)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Message Length Distribution', fontsize=14, fontweight='bold')
        ax2.set_xlim(0, min(500, self.df['message_length'].quantile(0.95)))
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '07_message_length_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated message length analysis")
    
    def plot_emoji_analysis(self):
        """Analyze emoji usage"""
        # Per person emoji count
        emoji_counts = {}
        for sender in self.df['sender'].unique():
            sender_msgs = self.df[self.df['sender'] == sender]['message']
            emojis = []
            for msg in sender_msgs:
                emojis.extend(self.extract_emojis(msg))
            emoji_counts[sender] = len(emojis)
        
        emoji_series = pd.Series(emoji_counts).sort_values(ascending=False)
        
        if emoji_series.empty or emoji_series.sum() == 0:
            print("⚠ No emoji usage detected")
            return
        
        plt.figure(figsize=(10, 6))
        colors = plt.cm.rainbow(np.linspace(0, 1, len(emoji_series)))
        bars = plt.barh(range(len(emoji_series)), emoji_series.values, color=colors, alpha=0.7)
        plt.yticks(range(len(emoji_series)), [name[:25] for name in emoji_series.index])
        plt.xlabel('Emoji Count')
        plt.title('Who Uses Emojis Most?', fontsize=14, fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # Add labels
        for i, (bar, val) in enumerate(zip(bars, emoji_series.values)):
            plt.text(val, i, f' {val}', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '08_emoji_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated emoji analysis")
    
    def plot_top_emojis_overall(self):
        """Plot top emojis used overall across all users"""
        emojis = []
        for msg in self.df['message']:
            emojis.extend(self.extract_emojis(msg))

        if not emojis:
            return

        emoji_counts = pd.Series(emojis).value_counts().head(10)

        plt.figure(figsize=(8, 5))
        plt.barh(emoji_counts.index, emoji_counts.values, color='#f1c40f')
        plt.xlabel('Count')
        plt.title('Top 10 Most Used Emojis', fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '12_top_emojis_overall.png'), dpi=300)
        plt.close()
        print("✓ Generated top emojis overall chart")
    
    def plot_response_time_boxplot(self):
        """Show response time distribution per person using boxplot"""
        rt_df = self.calculate_response_times()
        
        if rt_df.empty:
            return
        
        # Filter to people with enough responses
        responder_counts = rt_df['responder'].value_counts()
        frequent_responders = responder_counts[responder_counts >= 10].index
        rt_filtered = rt_df[rt_df['responder'].isin(frequent_responders)]
        
        if rt_filtered.empty:
            return
        
        plt.figure(figsize=(12, 6))
        sns.boxplot(x='responder', y='response_time_minutes', data=rt_filtered, palette='Set2')
        plt.yscale('log')
        plt.ylabel('Response Time (log scale, minutes)')
        plt.xlabel('Person')
        plt.title('Response Time Distribution (shows typical + outliers)', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '13_response_time_boxplot.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated response time boxplot")
    
    def plot_reply_speed_matrix(self):
        """Show who replies fastest to whom (for 2-person chats mainly)"""
        response_times = []
        
        for i in range(1, len(self.df)):
            prev_sender = self.df.iloc[i-1]['sender']
            curr_sender = self.df.iloc[i]['sender']
            
            if prev_sender != curr_sender:
                time_diff = (self.df.iloc[i]['timestamp'] - 
                           self.df.iloc[i-1]['timestamp']).total_seconds() / 60
                
                if 0 < time_diff < 1440:
                    response_times.append({
                        'from': prev_sender,
                        'to': curr_sender,
                        'response_time': time_diff
                    })
        
        if not response_times:
            return
        
        rt_df = pd.DataFrame(response_times)
        
        # Create pivot table
        matrix = rt_df.groupby(['from', 'to'])['response_time'].median().unstack(fill_value=np.nan)
        
        # Only create if meaningful (at least 2x2)
        if matrix.shape[0] < 2 or matrix.shape[1] < 2:
            return
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            matrix, 
            annot=True, 
            fmt='.0f', 
            cmap='RdYlGn_r', 
            cbar_kws={'label': 'Median Reply Time (min)'},
            linewidths=1,
            linecolor='white'
        )
        plt.xlabel('Responder')
        plt.ylabel('Original Sender')
        plt.title('Who Replies Fastest to Whom? (median minutes)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '14_reply_speed_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated reply speed matrix")
    
    def plot_question_frequency(self):
        """Analyze question asking patterns"""
        self.df['has_question'] = self.df['message'].str.contains(r'\?', regex=True)
        
        question_counts = self.df.groupby('sender')['has_question'].sum().sort_values(ascending=False)
        message_counts = self.df['sender'].value_counts()
        
        question_rate = (question_counts / message_counts * 100).sort_values(ascending=False)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Raw counts
        colors = plt.cm.Set2(range(len(question_counts)))
        ax1.bar(range(len(question_counts)), question_counts.values, color=colors, alpha=0.7)
        ax1.set_xticks(range(len(question_counts)))
        ax1.set_xticklabels([name[:15] for name in question_counts.index], rotation=45, ha='right')
        ax1.set_ylabel('Number of Questions')
        ax1.set_title('Who Asks More Questions?', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        # Percentage
        ax2.bar(range(len(question_rate)), question_rate.values, color=colors, alpha=0.7)
        ax2.set_xticks(range(len(question_rate)))
        ax2.set_xticklabels([name[:15] for name in question_rate.index], rotation=45, ha='right')
        ax2.set_ylabel('Question Rate (%)')
        ax2.set_title('Questions as % of Messages', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '09_question_frequency.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated question frequency analysis")
    
    def plot_conversation_gaps(self):
        """Analyze longest gaps in conversation"""
        time_gap = self.df['timestamp'].diff()
        df_with_gaps = self.df.copy()
        df_with_gaps['time_gap'] = time_gap
        top_gaps = df_with_gaps.nlargest(10, 'time_gap')[['timestamp', 'time_gap', 'sender']]
        
        plt.figure(figsize=(12, 6))
        gap_hours = top_gaps['time_gap'].dt.total_seconds() / 3600
        colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(gap_hours)))
        bars = plt.barh(range(len(gap_hours)), gap_hours, color=colors)
        
        plt.yticks(range(len(gap_hours)), 
                  [f"{row['timestamp'].strftime('%Y-%m-%d')} ({row['sender'][:15]})" 
                   for _, row in top_gaps.iterrows()])
        plt.xlabel('Gap Duration (hours)')
        plt.title('Longest Conversation Gaps (Hall of Shame)', fontsize=14, fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # Add labels
        for i, (bar, val) in enumerate(zip(bars, gap_hours)):
            days = val / 24
            label = f'{days:.1f}d' if days >= 1 else f'{val:.1f}h'
            plt.text(val, i, f' {label}', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '10_conversation_gaps.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated conversation gaps analysis")
    
    def plot_daily_streak(self):
        """Calculate daily messaging streak"""
        daily_counts = self.df.groupby(self.df['timestamp'].dt.date).size()
        dates = pd.date_range(daily_counts.index.min(), daily_counts.index.max())
        daily_series = daily_counts.reindex(dates, fill_value=0)
        
        # Find longest streak
        current_streak = 0
        max_streak = 0
        for count in daily_series:
            if count > 0:
                current_streak += 1
                max_streak = max(max_streak, current_streak)
            else:
                current_streak = 0
        
        plt.figure(figsize=(14, 6))
        plt.plot(daily_series.index, daily_series.values, linewidth=2, color='#3498db')
        plt.fill_between(daily_series.index, daily_series.values, alpha=0.3, color='#3498db')
        plt.xlabel('Date')
        plt.ylabel('Messages per Day')
        plt.title(f'Daily Message Activity (Longest Streak: {max_streak} days)', 
                 fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '11_daily_streak.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated daily streak chart")
    
    def generate_summary_stats(self, imbalance_data=None):
        """
        Generate a summary statistics report
        
        Args:
            imbalance_data: Tuple of (score, category) for 2-person chats, or None
        """
        rt_df = self.calculate_response_times()
        
        # Calculate percentiles
        p50 = np.percentile(rt_df['response_time_minutes'], 50) if not rt_df.empty else None
        p90 = np.percentile(rt_df['response_time_minutes'], 90) if not rt_df.empty else None
        p99 = np.percentile(rt_df['response_time_minutes'], 99) if not rt_df.empty else None
        
        # Calculate median response time per person
        fastest_responder = 'N/A'
        slowest_responder = 'N/A'
        if not rt_df.empty:
            median_by_person = (
                rt_df.groupby('responder')['response_time_minutes']
                .median()
                .sort_values()
            )
            if len(median_by_person) > 0:
                fastest = median_by_person.index[0]
                fastest_time = median_by_person.iloc[0]
                fastest_responder = f"{fastest[:20]} ({self.format_duration(fastest_time)})"
                
                slowest = median_by_person.index[-1]
                slowest_time = median_by_person.iloc[-1]
                slowest_responder = f"{slowest[:20]} ({self.format_duration(slowest_time)})"
        
        stats = {
            'Total Messages': len(self.df),
            'Participants': len(self.df['sender'].unique()),
            'Date Range': f"{self.df['timestamp'].min().date()} to {self.df['timestamp'].max().date()}",
            'Days Active': (self.df['timestamp'].max() - self.df['timestamp'].min()).days,
            'Avg Messages/Day': f"{len(self.df) / max((self.df['timestamp'].max() - self.df['timestamp'].min()).days, 1):.1f}",
            'P50 Response Time': self.format_duration(p50) if p50 is not None else 'N/A',
            'P90 Response Time': self.format_duration(p90) if p90 is not None else 'N/A',
            'Worst-Case Reply (P99)': self.format_duration(p99) if p99 is not None else 'N/A',
            'Fastest Responder': fastest_responder,
            'Slowest Responder': slowest_responder,
        }
        
        # Create summary visualization
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.axis('off')
        
        title_text = "WhatsApp Chat Analytics Summary"
        subtitle_text = "(Programmer Style Stats)"
        
        y_pos = 0.95
        ax.text(0.5, y_pos, title_text, ha='center', va='top', 
               fontsize=20, fontweight='bold')
        y_pos -= 0.08
        ax.text(0.5, y_pos, subtitle_text, ha='center', va='top', 
               fontsize=14, style='italic', color='gray')
        y_pos -= 0.1
        
        for key, value in stats.items():
            ax.text(0.25, y_pos, key + ':', ha='left', va='top', 
                   fontsize=12, fontweight='bold')
            ax.text(0.75, y_pos, str(value), ha='right', va='top', 
                   fontsize=12, color='#2c3e50')
            y_pos -= 0.08
        
        # Add imbalance score if provided (for 2-person chats)
        if imbalance_data is not None:
            score, category = imbalance_data
            ax.text(0.25, y_pos, 'Effort Imbalance:', ha='left', va='top', 
                   fontsize=12, fontweight='bold')
            ax.text(0.75, y_pos, f'{score:.1f} / 100 ({category})', 
                   ha='right', va='top', fontsize=12, color='#2c3e50')
            y_pos -= 0.08
        
        # Add top contributors
        y_pos -= 0.05
        ax.text(0.5, y_pos, 'Top Contributors', ha='center', va='top',
               fontsize=14, fontweight='bold', color='#e74c3c')
        y_pos -= 0.08
        
        top_senders = self.df['sender'].value_counts().head(3)
        for sender, count in top_senders.items():
            pct = (count / len(self.df)) * 100
            ax.text(0.5, y_pos, f"[TOP] {sender[:30]}: {count} msgs ({pct:.1f}%)",
                   ha='center', va='top', fontsize=11)
            y_pos -= 0.06
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, '00_summary_stats.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Generated summary statistics")
        
        return stats
    
    def detect_conversation_asymmetry(self):
        """Detect if one person consistently replies faster (conversation imbalance)"""
        response_times = []
        
        for i in range(1, len(self.df)):
            prev_sender = self.df.iloc[i-1]['sender']
            curr_sender = self.df.iloc[i]['sender']
            
            if prev_sender != curr_sender:
                time_diff = (self.df.iloc[i]['timestamp'] - 
                           self.df.iloc[i-1]['timestamp']).total_seconds() / 60
                
                if 0 < time_diff < 1440:
                    response_times.append({
                        'from': prev_sender,
                        'to': curr_sender,
                        'response_time': time_diff
                    })
        
        if not response_times:
            return
        
        rt_df = pd.DataFrame(response_times)
        
        # Only meaningful for 2-person chats or small groups
        unique_people = pd.unique(rt_df[['from', 'to']].values.ravel())
        if len(unique_people) != 2:
            print("ℹ Asymmetry detection skipped (not a 2-person chat)")
            return
        
        # Calculate median reply times for each direction
        person_a, person_b = unique_people[0], unique_people[1]
        
        a_to_b = rt_df[(rt_df['from'] == person_a) & (rt_df['to'] == person_b)]['response_time']
        b_to_a = rt_df[(rt_df['from'] == person_b) & (rt_df['to'] == person_a)]['response_time']
        
        if len(a_to_b) < 5 or len(b_to_a) < 5:
            return
        
        median_a_to_b = a_to_b.median()
        median_b_to_a = b_to_a.median()
        
        # Detect imbalance
        ratio = max(median_a_to_b, median_b_to_a) / min(median_a_to_b, median_b_to_a)
        
        print("\n" + "="*60)
        print("📊 REPLY SPEED ASYMMETRY ANALYSIS")
        print("="*60)
        print(f"\n{person_a[:30]} → {person_b[:30]}")
        print(f"  Median reply time: {self.format_duration(median_b_to_a)}")
        print(f"\n{person_b[:30]} → {person_a[:30]}")
        print(f"  Median reply time: {self.format_duration(median_a_to_b)}")
        
        if ratio > 2.0:
            faster = person_b if median_b_to_a < median_a_to_b else person_a
            print(f"\n⚠️  REPLY SPEED IMBALANCE DETECTED")
            print(f"  {faster[:30]} replies {ratio:.1f}x faster on average")
            print(f"  This suggests potential responsiveness imbalance")
        elif ratio > 1.5:
            faster = person_b if median_b_to_a < median_a_to_b else person_a
            print(f"\n📌 Slight reply speed difference: {faster[:30]} replies ~{ratio:.1f}x faster")
        else:
            print(f"\n✅ Balanced reply speeds (ratio: {ratio:.1f}x)")
        
        print("="*60 + "\n")
    
    def classify_imbalance(self, score):
        """Classify imbalance score into human-readable category"""
        if score < 20:
            return "Balanced"
        if score < 40:
            return "Slight imbalance"
        if score < 60:
            return "Clear imbalance"
        if score < 80:
            return "Strong imbalance"
        return "One-sided / chasing"
    
    def plot_conversation_imbalance_score(self):
        """
        Conversation Imbalance Score (0–100)
        Measures how one-sided the conversation is.
        Only meaningful for 2-person chats.
        """

        participants = sorted(self.df['sender'].unique())
        if len(participants) != 2:
            print("ℹ Imbalance score skipped (not a 2-person chat)")
            return None

        A, B = participants

        # ---- Message imbalance ----
        msg_counts = self.df['sender'].value_counts()
        msg_A, msg_B = msg_counts[A], msg_counts[B]
        message_imbalance = abs(msg_A - msg_B) / (msg_A + msg_B)

        # ---- Initiation imbalance ----
        time_gap = self.df['timestamp'].diff().dt.total_seconds() / 3600
        starters = self.df[time_gap > self.CONVERSATION_GAP_HOURS]['sender'].value_counts()

        start_A = starters.get(A, 0)
        start_B = starters.get(B, 0)
        initiation_imbalance = (
            abs(start_A - start_B) / (start_A + start_B)
            if (start_A + start_B) > 0 else 0
        )

        # ---- Double-text imbalance ----
        double_texts = []
        streak = 1
        for i in range(1, len(self.df)):
            if self.df.iloc[i]['sender'] == self.df.iloc[i-1]['sender']:
                streak += 1
            else:
                if streak > 1:
                    # Count extra messages (effort), not just the streak itself
                    double_texts.extend([self.df.iloc[i-1]['sender']] * (streak - 1))
                streak = 1
        # Don't forget the final streak
        if streak > 1:
            double_texts.extend([self.df.iloc[-1]['sender']] * (streak - 1))

        dt_counts = pd.Series(double_texts).value_counts()
        dt_A = dt_counts.get(A, 0)
        dt_B = dt_counts.get(B, 0)
        double_text_imbalance = (
            abs(dt_A - dt_B) / (dt_A + dt_B)
            if (dt_A + dt_B) > 0 else 0
        )

        # ---- Final score ----
        score = (
            0.45 * message_imbalance +
            0.35 * initiation_imbalance +
            0.20 * double_text_imbalance
        ) * 100

        # ---- Determine carrier using weighted approach ----
        carrier_score_A = (
            0.45 * (msg_A / (msg_A + msg_B)) +
            0.35 * (start_A / (start_A + start_B) if (start_A + start_B) > 0 else 0.5) +
            0.20 * (dt_A / (dt_A + dt_B) if (dt_A + dt_B) > 0 else 0.5)
        )
        carrier = A if carrier_score_A > 0.5 else B
        
        # ---- Classify the score ----
        category = self.classify_imbalance(score)

        # ---- Plot (single bar, honest) ----
        plt.figure(figsize=(8, 4))
        plt.barh(['Effort Imbalance'], [score], color='#e74c3c', alpha=0.8)
        plt.xlim(0, 100)
        plt.xlabel('Imbalance Score (0 = balanced, 100 = one-sided)')
        plt.title('Conversation Effort Imbalance Score', fontsize=14, fontweight='bold')

        plt.text(score + 1, 0, f'{score:.1f}', va='center', fontweight='bold')
        
        # Annotate category and carrier
        plt.text(2, 0.3, f'Category: {category}', fontsize=10, style='italic')
        plt.text(2, 0.1, f'Likely carrier: {carrier[:20]}', fontsize=10, style='italic')

        plt.tight_layout()
        plt.savefig(
            os.path.join(self.output_dir, '15_conversation_imbalance_score.png'),
            dpi=300, bbox_inches='tight'
        )
        plt.close()

        print(f"✓ Conversation effort imbalance: {score:.1f} / 100 ({category})")
        
        return score, category
    
    def generate_all_visualizations(self):
        """Generate all visualizations"""
        print("\n🚀 Starting WhatsApp Chat Analysis...\n")
        
        self.parse_chat()
        
        print("\n📈 Generating visualizations...\n")
        
        # Calculate imbalance score first (if 2-person chat)
        imbalance_result = self.plot_conversation_imbalance_score()
        
        # Generate summary stats, passing imbalance data explicitly
        self.generate_summary_stats(imbalance_data=imbalance_result)
        
        self.plot_response_time_percentiles()
        self.plot_response_time_heatmap()
        self.plot_message_volume()
        self.plot_activity_patterns()
        self.plot_conversation_initiators()
        self.plot_double_text_frequency()
        self.plot_message_length_analysis()
        self.plot_emoji_analysis()
        self.plot_top_emojis_overall()
        self.plot_question_frequency()
        self.plot_conversation_gaps()
        self.plot_daily_streak()
        self.plot_response_time_boxplot()
        self.plot_reply_speed_matrix()
        
        # Run reply speed asymmetry detection (text output only)
        self.detect_conversation_asymmetry()
        
        print(f"\n✅ Analysis complete! All charts saved to '{self.output_dir}/' directory\n")
        print("📊 Generated visualizations:")
        print("   - 00_summary_stats.png")
        print("   - 01_response_time_percentiles.png")
        print("   - 02_response_time_heatmap.png")
        print("   - 03_message_volume.png")
        print("   - 04_activity_patterns.png")
        print("   - 05_conversation_initiators.png")
        print("   - 06_double_text_frequency.png")
        print("   - 07_message_length_analysis.png")
        print("   - 08_emoji_analysis.png")
        print("   - 09_question_frequency.png")
        print("   - 10_conversation_gaps.png")
        print("   - 11_daily_streak.png")
        print("   - 12_top_emojis_overall.png")
        print("   - 13_response_time_boxplot.png")
        print("   - 14_reply_speed_matrix.png")
        print("   - 15_conversation_imbalance_score.png")


def main():
    parser = argparse.ArgumentParser(
        description='WhatsApp Chat Analyzer - Generate programmer-style analytics from your exported chats'
    )
    parser.add_argument('chat_file', help='Path to WhatsApp chat export file (.txt)')
    parser.add_argument('-o', '--output', default='output', 
                       help='Output directory for generated charts (default: output)')
    
    args = parser.parse_args()
    
    analyzer = WhatsAppAnalyzer(args.chat_file, args.output)
    analyzer.generate_all_visualizations()


if __name__ == '__main__':
    main()