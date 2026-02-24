import streamlit as st
import cv2
from PIL import Image
import numpy as np
from datetime import date, datetime
import time
import pandas as pd
import os  # <-- Add this line

# Import our custom modules
from face_recognition_utils import FaceRecognitionSystem, capture_image_from_camera, draw_face_boxes
from attendance_manager import AttendanceManager
# ...existing code...

# Page configuration
st.set_page_config(
    page_title="Smart Attendance System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'face_system' not in st.session_state:
    st.session_state.face_system = FaceRecognitionSystem()

if 'attendance_manager' not in st.session_state:
    st.session_state.attendance_manager = AttendanceManager()

if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .error-message {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #f5c6cb;
    }
    .info-box {
        background-color: #e7f3ff;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.markdown('<h1 class="main-header">🎯 Smart Attendance System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("📊 System Overview")
        
        # Get attendance summary
        summary = st.session_state.attendance_manager.get_attendance_summary()
        registered_people = st.session_state.face_system.get_registered_names()
        
        st.metric("Registered People", len(registered_people))
        st.metric("Total Records", summary.get('total_records', 0))
        st.metric("Present Today", len(summary.get('people_present_today', [])))
        
        st.header("🔧 Quick Actions")
        
        if st.button("🔄 Refresh Data"):
            st.session_state.face_system.load_known_faces()
            st.experimental_rerun()
        
        if st.button("📥 Download Today's Report"):
            today_data = st.session_state.attendance_manager.get_attendance_by_date(date.today())
            if not today_data.empty:
                csv = today_data.to_csv(index=False)
                st.download_button(
                    label="💾 Download CSV",
                    data=csv,
                    file_name=f"attendance_{date.today()}.csv",
                    mime="text/csv"
                )
            else:
                st.warning("No attendance data for today")
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📝 Register New Person", 
        "✅ Mark Attendance", 
        "📋 View Attendance", 
        "👥 Manage People",
        "📈 Reports & Analytics"
    ])
    
    with tab1:
        register_new_person()
    
    with tab2:
        mark_attendance()
    
    with tab3:
        view_attendance()
    
    with tab4:
        manage_people()
    
    with tab5:
        reports_analytics()

def register_new_person():
    """Tab for registering new people"""
    st.header("📝 Register New Person")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Person Details")
        name = st.text_input("Enter Person's Name", placeholder="e.g., John Doe")
        
        if name:
            # Check if person already exists
            existing_names = st.session_state.face_system.get_registered_names()
            if name in existing_names:
                st.warning(f"⚠️ {name} is already registered!")
                return
        
        st.subheader("Capture Photo")
        
        # Image capture options
        capture_method = st.radio(
            "Choose capture method:",
            ["📷 Take Photo with Camera", "📁 Upload Image File"]
        )
        
        image = None
        
        if capture_method == "📷 Take Photo with Camera":
            if st.button("📸 Capture Image", type="primary"):
                with st.spinner("📷 Capturing image..."):
                    captured_image, message = capture_image_from_camera()
                    if captured_image is not None:
                        st.session_state.captured_image = captured_image
                        st.success(message)
                    else:
                        st.error(message)
            
            if 'captured_image' in st.session_state:
                image = st.session_state.captured_image
        
        elif capture_method == "📁 Upload Image File":
            uploaded_file = st.file_uploader(
                "Choose an image file", 
                type=['jpg', 'jpeg', 'png'],
                help="Upload a clear photo of the person's face"
            )
            
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                image = np.array(image)
    
    with col2:
        st.subheader("Preview")
        
        if image is not None:
            st.image(image, caption="Captured/Uploaded Image", use_column_width=True)
            
            # Register button
            if st.button("✅ Register Person", type="primary", disabled=not name):
                if name:
                    with st.spinner(f"🔄 Registering {name}..."):
                        success, message = st.session_state.face_system.register_face(name, image)
                        
                        if success:
                            st.success(f"✅ {message}")
                            # Clear the captured image
                            if 'captured_image' in st.session_state:
                                del st.session_state.captured_image
                            time.sleep(1)
                            st.experimental_rerun()
                        else:
                            st.error(f"❌ {message}")
                else:
                    st.error("Please enter a name")
        else:
            st.info("👆 Please capture or upload an image first")

def mark_attendance():
    """Tab for marking attendance"""
    st.header("✅ Mark Attendance")
    
    registered_people = st.session_state.face_system.get_registered_names()
    
    if not registered_people:
        st.warning("⚠️ No people registered yet. Please register people first.")
        return
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📷 Camera Recognition")
        
        # Camera controls
        camera_placeholder = st.empty()
        
        col_start, col_stop = st.columns(2)
        
        with col_start:
            start_camera = st.button("🎥 Start Camera", type="primary")
        
        with col_stop:
            stop_camera = st.button("⏹️ Stop Camera")
        
        if start_camera:
            st.session_state.camera_active = True
        
        if stop_camera:
            st.session_state.camera_active = False
        
        # Camera feed
        if st.session_state.camera_active:
            run_camera_recognition(camera_placeholder)
        
        st.subheader("📁 Upload Image")
        uploaded_file = st.file_uploader(
            "Or upload an image for recognition",
            type=['jpg', 'jpeg', 'png'],
            key="attendance_upload"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            image_array = np.array(image)
            
            with st.spinner("🔍 Recognizing faces..."):
                face_locations, recognized_names = st.session_state.face_system.recognize_faces(image_array)
                
                if face_locations:
                    # Draw boxes around faces
                    result_image = draw_face_boxes(image_array, face_locations, recognized_names)
                    st.image(result_image, caption="Recognition Result", use_column_width=True)
                    
                    # Mark attendance for recognized faces
                    for name, confidence in recognized_names:
                        if name != "Unknown" and confidence > 0.6:
                            success, message = st.session_state.attendance_manager.mark_attendance(name)
                            if success:
                                st.success(f"✅ {message}")
                            else:
                                st.warning(f"⚠️ {message}")
                else:
                    st.error("❌ No faces detected in the image")
    
    with col2:
        st.subheader("👥 Registered People")
        
        if registered_people:
            for person in registered_people:
                with st.expander(f"👤 {person}"):
                    # Check if attendance is marked today
                    is_marked = st.session_state.attendance_manager.is_attendance_marked_today(person)
                    
                    if is_marked:
                        st.success("✅ Attendance marked today")
                    else:
                        st.info("⏳ Attendance not marked today")
                        
                        # Manual attendance button
                        if st.button(f"Mark Present", key=f"manual_{person}"):
                            success, message = st.session_state.attendance_manager.mark_attendance(person)
                            if success:
                                st.success(message)
                                st.experimental_rerun()
                            else:
                                st.error(message)
        else:
            st.info("No people registered yet")
        
        st.subheader("📊 Today's Summary")
        today_attendance = st.session_state.attendance_manager.get_people_present_today()
        
        if today_attendance:
            st.write(f"**Present Today ({len(today_attendance)}):**")
            for person in today_attendance:
                st.write(f"✅ {person}")
        else:
            st.info("No one marked present today")

def run_camera_recognition(placeholder):
    """Run real-time camera recognition"""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        st.error("❌ Could not open camera")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    frame_count = 0
    
    while st.session_state.camera_active:
        ret, frame = cap.read()
        
        if not ret:
            st.error("❌ Could not read frame from camera")
            break
        
        # Process every 10th frame for performance
        if frame_count % 15 == 0:  # Reduced frequency for DeepFace
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Preprocess frame for better recognition
            processed_frame = preprocess_image(frame_rgb)
            
            # Recognize faces
            face_locations, recognized_names = st.session_state.face_system.recognize_faces(processed_frame)
            
            # Draw boxes and labels
            if face_locations:
                processed_frame = draw_face_boxes(processed_frame, face_locations, recognized_names)
                
                # Mark attendance for recognized faces
                for name, confidence in recognized_names:
                    if name != "Unknown" and confidence > 0.4:  # DeepFace threshold
                        success, message = st.session_state.attendance_manager.mark_attendance(name)
                        if success:
                            st.success(f"✅ {message}")
            
            # Display frame
            placeholder.image(processed_frame, channels="RGB", use_column_width=True)
        
        frame_count += 1
        
        # Small delay to prevent overwhelming the system
        time.sleep(0.1)
    
    cap.release()
    placeholder.empty()

def view_attendance():
    """Tab for viewing attendance records"""
    st.header("📋 View Attendance Records")
    
    # Get attendance data
    attendance_df = st.session_state.attendance_manager.get_attendance_data()
    
    if attendance_df.empty:
        st.info("📝 No attendance records found")
        return
    
    # Filters
    st.subheader("🔍 Filters")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Date filter
        date_option = st.selectbox(
            "Filter by Date",
            ["All Dates", "Today", "This Week", "This Month", "Custom Range"]
        )
    
    with col2:
        # Person filter
        all_people = ["All People"] + sorted(attendance_df['Name'].unique().tolist())
        selected_person = st.selectbox("Filter by Person", all_people)
    
    with col3:
        # Status filter
        all_status = ["All Status"] + sorted(attendance_df['Status'].unique().tolist())
        selected_status = st.selectbox("Filter by Status", all_status)
    
    # Apply filters
    filtered_df = attendance_df.copy()
    
    # Date filtering
    if date_option == "Today":
        today = date.today().strftime("%Y-%m-%d")
        filtered_df = filtered_df[filtered_df['Date'] == today]
    elif date_option == "Custom Range":
        col_start, col_end = st.columns(2)
        with col_start:
            start_date = st.date_input("Start Date")
        with col_end:
            end_date = st.date_input("End Date")
        
        if start_date <= end_date:
            start_str = start_date.strftime("%Y-%m-%d")
            end_str = end_date.strftime("%Y-%m-%d")
            filtered_df = filtered_df[
                (filtered_df['Date'] >= start_str) & 
                (filtered_df['Date'] <= end_str)
            ]
    
    # Person filtering
    if selected_person != "All People":
        filtered_df = filtered_df[filtered_df['Name'] == selected_person]
    
    # Status filtering
    if selected_status != "All Status":
        filtered_df = filtered_df[filtered_df['Status'] == selected_status]
    
    # Display results
    st.subheader(f"📊 Results ({len(filtered_df)} records)")
    
    if not filtered_df.empty:
        # Display dataframe
        st.dataframe(filtered_df, use_container_width=True)
        
        # Export options
        col1, col2 = st.columns(2)
        
        with col1:
            # Download filtered data
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Filtered Data",
                data=csv,
                file_name=f"attendance_filtered_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        with col2:
            # Download all data
            all_csv = attendance_df.to_csv(index=False)
            st.download_button(
                label="📥 Download All Data",
                data=all_csv,
                file_name=f"attendance_all_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    else:
        st.info("No records match the selected filters")

def manage_people():
    """Tab for managing registered people"""
    st.header("👥 Manage Registered People")
    
    registered_people = st.session_state.face_system.get_registered_names()
    
    if not registered_people:
        st.info("👤 No people registered yet")
        return
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("👥 Registered People")
        
        for person in registered_people:
            with st.expander(f"👤 {person}", expanded=False):
                # Show person's image if available
                image_path = f"data/images/{person}.jpg"
                try:
                    if os.path.exists(image_path):
                        image = Image.open(image_path)
                        st.image(image, caption=f"{person}'s Photo", width=200)
                    else:
                        st.info("No image available")
                except:
                    st.warning("Could not load image")
                
                # Person statistics
                person_attendance = st.session_state.attendance_manager.get_attendance_by_person(person)
                st.metric("Total Attendance", len(person_attendance))
                
                if not person_attendance.empty:
                    last_attendance = person_attendance.iloc[0]
                    st.write(f"**Last Seen:** {last_attendance['Date']} at {last_attendance['Time']}")
                
                # Delete button
                if st.button(f"🗑️ Delete {person}", key=f"delete_{person}", type="secondary"):
                    success, message = st.session_state.face_system.delete_person(person)
                    if success:
                        st.success(message)
                        time.sleep(1)
                        st.experimental_rerun()
                    else:
                        st.error(message)
    
    with col2:
        st.subheader("📊 People Statistics")
        
        # Overall stats
        total_people = len(registered_people)
        st.metric("Total Registered", total_people)
        
        # Attendance stats per person
        if total_people > 0:
            attendance_counts = {}
            for person in registered_people:
                person_data = st.session_state.attendance_manager.get_attendance_by_person(person)
                attendance_counts[person] = len(person_data)
            
            # Create a chart
            if attendance_counts:
                df_chart = pd.DataFrame(
                    list(attendance_counts.items()),
                    columns=['Person', 'Attendance Count']
                )
                st.bar_chart(df_chart.set_index('Person'))
        
        st.subheader("🔧 Bulk Operations")
        
        if st.button("⚠️ Clear All People", type="secondary"):
            st.warning("This will delete all registered people. This action cannot be undone!")
            if st.button("Confirm Delete All", type="secondary"):
                # Delete all people
                for person in registered_people:
                    st.session_state.face_system.delete_person(person)
                st.success("All people deleted")
                st.experimental_rerun()

def reports_analytics():
    """Tab for reports and analytics"""
    st.header("📈 Reports & Analytics")
    
    attendance_df = st.session_state.attendance_manager.get_attendance_data()
    
    if attendance_df.empty:
        st.info("📊 No data available for analytics")
        return
    
    # Summary statistics
    summary = st.session_state.attendance_manager.get_attendance_summary()
    stats = st.session_state.attendance_manager.get_attendance_statistics()
    
    # Display key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", summary.get('total_records', 0))
    
    with col2:
        st.metric("Unique People", summary.get('unique_people', 0))
    
    with col3:
        st.metric("Total Days", stats.get('total_days', 0))
    
    with col4:
        avg_attendance = stats.get('average_daily_attendance', 0)
        st.metric("Avg Daily Attendance", f"{avg_attendance:.1f}")
    
    # Charts and visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📅 Attendance by Day of Week")
        if 'attendance_by_day' in stats and stats['attendance_by_day']:
            day_df = pd.DataFrame(
                list(stats['attendance_by_day'].items()),
                columns=['Day', 'Count']
            )
            st.bar_chart(day_df.set_index('Day'))
        else:
            st.info("No data available")
    
    with col2:
        st.subheader("📊 Attendance Trend")
        if not attendance_df.empty:
            # Group by date
            attendance_df['Date'] = pd.to_datetime(attendance_df['Date'])
            daily_counts = attendance_df.groupby('Date').size().reset_index(name='Count')
            st.line_chart(daily_counts.set_index('Date'))
        else:
            st.info("No data available")
    
    # Monthly report
    st.subheader("📅 Monthly Report")
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_month = st.selectbox("Select Month", range(1, 13), index=datetime.now().month-1)
    
    with col2:
        selected_year = st.selectbox("Select Year", range(2020, 2030), index=datetime.now().year-2020)
    
    monthly_data = st.session_state.attendance_manager.get_monthly_report(selected_month, selected_year)
    
    if not monthly_data.empty:
        st.dataframe(monthly_data, use_container_width=True)
        
        # Download monthly report
        csv = monthly_data.to_csv(index=False)
        month_name = datetime(selected_year, selected_month, 1).strftime("%B")
        st.download_button(
            label=f"📥 Download {month_name} {selected_year} Report",
            data=csv,
            file_name=f"attendance_{month_name}_{selected_year}.csv",
            mime="text/csv"
        )
    else:
        st.info(f"No attendance data found for {datetime(selected_year, selected_month, 1).strftime('%B %Y')}")

if __name__ == "__main__":
    main()