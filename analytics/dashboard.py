"""
Analytics Dashboard
===================

Creates interactive visualizations for performance analytics.

Uses Streamlit for web-based dashboard display.

UNIQUE FEATURE: Interactive analytics visualization
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List
import pandas as pd
import inspect


def _supports_width_plot():
    try:
        return 'width' in inspect.signature(st.plotly_chart).parameters
    except Exception:
        return False

def plotly_full_width(fig, **kwargs):
    """Render a full-width Plotly chart, compatible with old/new Streamlit APIs."""
    if _supports_width_plot():
        kwargs.pop('use_container_width', None)
        return st.plotly_chart(fig, width='stretch', **kwargs)
    else:
        return st.plotly_chart(fig, use_container_width=True, **kwargs)


def create_analytics_dashboard(analyzer, student_id: str = None):
    """
    Creates interactive analytics dashboard in Streamlit.
    
    Args:
        analyzer: PerformanceAnalyzer instance
        student_id: Optional student ID for individual analysis
    """
    st.header("📊 Performance Analytics Dashboard")
    
    if student_id:
        _show_student_dashboard(analyzer, student_id)
    else:
        _show_overview_dashboard(analyzer)


def _show_student_dashboard(analyzer, student_id: str):
    """Shows individual student analytics"""
    
    analysis = analyzer.analyze_student(student_id)
    
    if 'error' in analysis:
        st.error(analysis['error'])
        return
    
    # Overview section
    st.subheader("📈 Performance Overview")
    overview = analysis['overview']
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Exams", overview['total_exams'])
    
    with col2:
        st.metric("Average Score", f"{overview['average_score']:.1f}")
    
    with col3:
        st.metric("Improvement", f"{overview['improvement_rate']:+.1f}%")
    
    with col4:
        st.metric("Level", overview['performance_level'])
    
    # Learning curve
    st.subheader("📉 Learning Curve")
    curve = analysis['learning_curve']
    
    if 'scores' in curve:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=curve['scores'],
            mode='lines+markers',
            name='Score',
            line=dict(color='blue', width=2)
        ))
        fig.update_layout(
            title='Exam Score Progression',
            xaxis_title='Exam Number',
            yaxis_title='Score (%)',
            height=300
        )
        plotly_full_width(fig)
        
        st.info(f"**Trend:** {curve['trend']} ({curve['improvement']:+.1f}% change)")
    
    # Topic analysis
    st.subheader("📚 Topic-wise Performance")
    topic_data = analysis['topic_analysis']
    
    if 'topics' in topic_data and topic_data['topics']:
        df = pd.DataFrame(topic_data['topics'])
        
        fig = px.bar(df, x='topic', y='accuracy', color='strength',
                    title='Accuracy by Topic',
                    labels={'accuracy': 'Accuracy (%)', 'topic': 'Topic'},
                    color_discrete_map={'Strong': 'green', 'Moderate': 'yellow', 'Weak': 'red'})
        fig.update_layout(height=300)
        plotly_full_width(fig)
        
        col1, col2 = st.columns(2)
        with col1:
            if topic_data['strongest']:
                st.success(f"💪 **Strongest:** {topic_data['strongest']['topic']} ({topic_data['strongest']['accuracy']:.1f}%)")
        with col2:
            if topic_data['weakest']:
                st.warning(f"⚠️ **Needs Work:** {topic_data['weakest']['topic']} ({topic_data['weakest']['accuracy']:.1f}%)")
    
    # Difficulty analysis
    st.subheader("⚡ Difficulty Level Mastery")
    diff_data = analysis['difficulty_analysis']['by_level']
    
    diff_df = pd.DataFrame([
        {'Level': level, 'Accuracy': data['accuracy'], 'Attempted': data['attempted']}
        for level, data in diff_data.items()
    ])
    
    fig = go.Figure(data=[
        go.Bar(name='Accuracy %', x=diff_df['Level'], y=diff_df['Accuracy'])
    ])
    fig.update_layout(title='Performance by Difficulty', height=300)
    plotly_full_width(fig)
    
    if analysis['difficulty_analysis']['ready_for_harder']:
        st.success("✅ Ready for harder challenges!")
    
    # Bloom analysis
    st.subheader("🎯 Bloom's Taxonomy Mastery")
    bloom_data = analysis['bloom_analysis']['by_level']
    
    bloom_df = pd.DataFrame([
        {'Level': level, 'Accuracy': data['accuracy'], 'Mastered': '✓' if data['mastery'] else '✗'}
        for level, data in bloom_data.items() if data['attempted'] > 0
    ])
    
    if not bloom_df.empty:
        fig = go.Figure(data=[
            go.Scatterpolar(
                r=bloom_df['Accuracy'],
                theta=bloom_df['Level'],
                fill='toself',
                name='Mastery Level'
            )
        ])
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            title='Cognitive Skills Radar',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.info(f"**Highest Mastery:** {analysis['bloom_analysis']['highest_mastery']} level "
               f"({analysis['bloom_analysis']['cognitive_level']})")
    
    # Recommendations
    st.subheader("💡 Personalized Recommendations")
    for rec in analysis['recommendations']:
        st.write(f"- {rec}")


def _show_overview_dashboard(analyzer):
    """Shows class/overview analytics"""
    
    st.subheader("🎓 Class Overview")
    
    students = analyzer.student_model.get_all_students()
    
    if not students:
        st.info("No student data available yet")
        return
    
    # Comparison
    comparison = analyzer.compare_students(students)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Students", len(students))
    
    with col2:
        st.metric("Class Average", f"{comparison['class_average']:.1f}")
    
    with col3:
        if comparison['top_performer']:
            st.metric("Top Performer", comparison['top_performer']['name'])
    
    # Student comparison chart
    if comparison['students']:
        df = pd.DataFrame(comparison['students'])
        
        fig = px.bar(df, x='name', y='average_score',
                    title='Student Performance Comparison',
                    labels={'average_score': 'Average Score', 'name': 'Student'})
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Most improved
    if comparison['most_improved']:
        st.success(f"🌟 **Most Improved:** {comparison['most_improved']['name']} "
                  f"({comparison['most_improved']['improvement_rate']:+.1f}%)")


def create_question_quality_chart(quality_scores: List[float]):
    """
    Creates chart for question quality distribution.
    
    Args:
        quality_scores: List of quality scores (0-1)
    """
    if not quality_scores:
        st.info("No quality data available")
        return
    
    # Categorize scores
    excellent = sum(1 for s in quality_scores if s >= 0.8)
    good = sum(1 for s in quality_scores if 0.6 <= s < 0.8)
    fair = sum(1 for s in quality_scores if 0.4 <= s < 0.6)
    poor = sum(1 for s in quality_scores if s < 0.4)
    
    fig = go.Figure(data=[go.Pie(
        labels=['Excellent', 'Good', 'Fair', 'Poor'],
        values=[excellent, good, fair, poor],
        marker=dict(colors=['green', 'lightgreen', 'yellow', 'red'])
    )])
    fig.update_layout(title='Question Quality Distribution')
    
    plotly_full_width(fig)


def create_difficulty_distribution_chart(questions: List[Dict]):
    """
    Creates chart for difficulty distribution.
    
    Args:
        questions: List of question dictionaries with 'difficulty' key
    """
    if not questions:
        st.info("No questions to analyze")
        return
    
    easy = sum(1 for q in questions if q.get('difficulty') == 'Easy')
    medium = sum(1 for q in questions if q.get('difficulty') == 'Medium')
    hard = sum(1 for q in questions if q.get('difficulty') == 'Hard')
    
    fig = go.Figure(data=[go.Bar(
        x=['Easy', 'Medium', 'Hard'],
        y=[easy, medium, hard],
        marker=dict(color=['lightblue', 'blue', 'darkblue'])
    )])
    fig.update_layout(title='Difficulty Distribution', height=300)
    
    plotly_full_width(fig)


def create_bloom_distribution_chart(questions: List[Dict]):
    """
    Creates chart for Bloom taxonomy distribution.
    
    Args:
        questions: List of question dictionaries with 'bloom_level' key
    """
    if not questions:
        st.info("No questions to analyze")
        return
    
    bloom_counts = {}
    for q in questions:
        level = q.get('bloom_level', 'Unknown')
        bloom_counts[level] = bloom_counts.get(level, 0) + 1
    
    fig = go.Figure(data=[go.Bar(
        x=list(bloom_counts.keys()),
        y=list(bloom_counts.values()),
        marker=dict(color='purple')
    )])
    fig.update_layout(title="Bloom's Taxonomy Distribution", height=300)
    
    st.plotly_chart(fig, use_container_width=True)
