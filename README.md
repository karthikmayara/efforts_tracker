

# WhatsApp Chat Analyzer 📊

A **behavior-focused analytics tool** that generates deep, honest insights from exported WhatsApp chats.
Designed for **programmer-style analysis**, not fluffy summaries.

This tool analyzes **how people actually behave in conversations**: effort, responsiveness, imbalance, and patterns over time.

---

## ✨ What This Tool Does

Given a WhatsApp chat export (`.txt`), it generates **visual analytics** covering:

* ⏱️ Response time distributions (P50 / P90 / P99)
* 🔥 Daily & hourly activity patterns
* 📈 Message volume trends
* 🧠 Conversation initiation behavior
* 📩 Double-texting (effort-based, not naive counts)
* 🧮 Conversation Effort Imbalance Score (2-person chats)
* 😄 Emoji usage (per person + overall)
* ❓ Question-asking behavior
* 🕳️ Long conversation gaps
* 🔁 Daily messaging streaks
* ⚖️ Reply speed asymmetry (text report)

All outputs are saved as **high-resolution PNG charts**.

---

## 🎯 Key Philosophy

* **Honest metrics over pretty charts**
* **Effort ≠ message count**
* **Percentiles > averages**
* **Imbalance is measured, not guessed**

If a metric can mislead, it’s either corrected or clearly labeled.

---

## 📦 Requirements

### Required

* Python 3.8+
* pandas
* numpy
* matplotlib
* seaborn

### Optional (Recommended)

* `emoji` — for accurate emoji detection (handles compound emojis correctly)

```bash
pip install pandas numpy matplotlib seaborn emoji
```

If `emoji` is not installed, the tool falls back to a regex-based method (documented and transparent, but less accurate).

---

## 📁 Input Format

* WhatsApp **exported chat text file** (`.txt`)
* Works with:

  * Android / iOS exports
  * 12h / 24h time formats
  * Multiple common WhatsApp date formats

> Media messages are ignored automatically.

---

## 🚀 How to Run

```bash
python analyser.py chat.txt
```

Optional output directory:

```bash
python analyser.py chat.txt -o output
```

All charts will be saved in the output folder.

---

## 📊 Generated Outputs

| File                                  | Description                                |
| ------------------------------------- | ------------------------------------------ |
| `00_summary_stats.png`                | High-level conversation summary            |
| `01_response_time_percentiles.png`    | P50 / P90 / P99 reply times                |
| `02_response_time_heatmap.png`        | Overall response rhythm (all participants) |
| `03_message_volume.png`               | Messages per day + rolling average         |
| `04_activity_patterns.png`            | Activity by hour & weekday                 |
| `05_conversation_initiators.png`      | Who starts conversations                   |
| `06_double_text_frequency.png`        | Effort-based double texting                |
| `07_message_length_analysis.png`      | Message length patterns                    |
| `08_emoji_analysis.png`               | Emoji usage per person                     |
| `09_question_frequency.png`           | Question-asking behavior                   |
| `10_conversation_gaps.png`            | Longest reply gaps                         |
| `11_daily_streak.png`                 | Daily messaging streak                     |
| `12_top_emojis_overall.png`           | Top emojis used                            |
| `13_response_time_boxplot.png`        | Reply time distributions                   |
| `14_reply_speed_matrix.png`           | Who replies fastest to whom                |
| `15_conversation_imbalance_score.png` | Effort imbalance score                     |

---

## ⚖️ Conversation Effort Imbalance Score

Only calculated for **2-person chats**.

The score measures **how one-sided a conversation is**, based on:

* Message volume (45%)
* Conversation initiation (35%)
* Double-text effort (20%)

### Interpretation

| Score  | Meaning             |
| ------ | ------------------- |
| 0–20   | Balanced            |
| 20–40  | Slight imbalance    |
| 40–60  | Clear imbalance     |
| 60–80  | Strong imbalance    |
| 80–100 | One-sided / chasing |

The chart also shows the **likely effort carrier**, based on weighted contribution.

---

## ⚠️ Known Limitations

* Emoji fallback mode may split compound emojis (fixed if `emoji` is installed)
* Imbalance score is **not computed for group chats**
* Very short chats may produce limited insights
* Media-only days count as inactive (by design)

All limitations are explicit—no hidden assumptions.

---

## 🧠 What This Is *Not*

* ❌ Not sentiment analysis
* ❌ Not psychological diagnosis
* ❌ Not relationship advice
* ❌ Not a “score your partner” tool

This is **behavioral data analysis**, nothing more.

---

## 🛑 Privacy

* No network calls
* No uploads
* No tracking
* Everything runs **locally**

Your chat never leaves your machine.


