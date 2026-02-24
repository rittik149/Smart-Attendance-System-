import pandas as pd
import os
from datetime import datetime, date
import streamlit as st

class AttendanceManager:
    def __init__(self, csv_file="data/attendance.csv"):
        self.csv_file = csv_file
        self.ensure_data_directory()
        self.ensure_csv_exists()
    
    def ensure_data_directory(self):
        """Create data directory if it doesn't exist"""
        os.makedirs("data", exist_ok=True)
    
    def ensure_csv_exists(self):
        """Create CSV file with headers if it doesn't exist"""
        if not os.path.exists(self.csv_file):
            df = pd.DataFrame(columns=['Name', 'Date', 'Time', 'Status'])
            df.to_csv(self.csv_file, index=False)
    
    def mark_attendance(self, name, status="Present"):
        """Mark attendance for a person"""
        try:
            current_date = date.today().strftime("%Y-%m-%d")
            current_time = datetime.now().strftime("%H:%M:%S")
            
            # Check if attendance already marked today
            if self.is_attendance_marked_today(name):
                return False, f"Attendance already marked for {name} today"
            
            # Read existing data
            df = pd.read_csv(self.csv_file)
            
            # Create new record
            new_record = {
                'Name': name,
                'Date': current_date,
                'Time': current_time,
                'Status': status
            }
            
            # Add new record using pd.concat instead of deprecated append
            new_df = pd.DataFrame([new_record])
            df = pd.concat([df, new_df], ignore_index=True)
            
            # Save to CSV
            df.to_csv(self.csv_file, index=False)
            
            return True, f"Attendance marked for {name} at {current_time}"
            
        except Exception as e:
            return False, f"Error marking attendance: {str(e)}"
    
    def is_attendance_marked_today(self, name):
        """Check if attendance is already marked for a person today"""
        try:
            if not os.path.exists(self.csv_file):
                return False
            
            df = pd.read_csv(self.csv_file)
            current_date = date.today().strftime("%Y-%m-%d")
            
            # Check if there's a record for this person today
            today_records = df[(df['Name'] == name) & (df['Date'] == current_date)]
            
            return len(today_records) > 0
            
        except Exception as e:
            st.error(f"Error checking attendance: {str(e)}")
            return False
    
    def get_attendance_data(self):
        """Get all attendance data"""
        try:
            if not os.path.exists(self.csv_file):
                return pd.DataFrame(columns=['Name', 'Date', 'Time', 'Status'])
            
            df = pd.read_csv(self.csv_file)
            
            # Sort by date and time (most recent first)
            if not df.empty:
                df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
                df = df.sort_values('DateTime', ascending=False)
                df = df.drop('DateTime', axis=1)
            
            return df
            
        except Exception as e:
            st.error(f"Error reading attendance data: {str(e)}")
            return pd.DataFrame(columns=['Name', 'Date', 'Time', 'Status'])
    
    def get_attendance_by_date(self, target_date):
        """Get attendance data for a specific date"""
        try:
            df = self.get_attendance_data()
            if df.empty:
                return df
            
            date_str = target_date.strftime("%Y-%m-%d")
            filtered_df = df[df['Date'] == date_str]
            
            return filtered_df
            
        except Exception as e:
            st.error(f"Error filtering attendance by date: {str(e)}")
            return pd.DataFrame(columns=['Name', 'Date', 'Time', 'Status'])
    
    def get_attendance_by_person(self, person_name):
        """Get attendance data for a specific person"""
        try:
            df = self.get_attendance_data()
            if df.empty:
                return df
            
            filtered_df = df[df['Name'] == person_name]
            
            return filtered_df
            
        except Exception as e:
            st.error(f"Error filtering attendance by person: {str(e)}")
            return pd.DataFrame(columns=['Name', 'Date', 'Time', 'Status'])
    
    def get_attendance_summary(self):
        """Get attendance summary statistics"""
        try:
            df = self.get_attendance_data()
            if df.empty:
                return {}
            
            summary = {
                'total_records': len(df),
                'unique_people': df['Name'].nunique(),
                'date_range': {
                    'start': df['Date'].min() if not df.empty else None,
                    'end': df['Date'].max() if not df.empty else None
                },
                'status_counts': df['Status'].value_counts().to_dict() if not df.empty else {},
                'people_present_today': self.get_people_present_today()
            }
            
            return summary
            
        except Exception as e:
            st.error(f"Error generating attendance summary: {str(e)}")
            return {}
    
    def get_people_present_today(self):
        """Get list of people present today"""
        try:
            current_date = date.today().strftime("%Y-%m-%d")
            df = self.get_attendance_by_date(date.today())
            
            if df.empty:
                return []
            
            return df['Name'].tolist()
            
        except Exception as e:
            st.error(f"Error getting today's attendance: {str(e)}")
            return []
    
    def export_attendance(self, start_date=None, end_date=None, person_name=None):
        """Export attendance data with optional filters"""
        try:
            df = self.get_attendance_data()
            
            if df.empty:
                return None, "No attendance data to export"
            
            # Apply filters
            if start_date:
                start_date_str = start_date.strftime("%Y-%m-%d")
                df = df[df['Date'] >= start_date_str]
            
            if end_date:
                end_date_str = end_date.strftime("%Y-%m-%d")
                df = df[df['Date'] <= end_date_str]
            
            if person_name:
                df = df[df['Name'] == person_name]
            
            if df.empty:
                return None, "No data found for the specified filters"
            
            return df, f"Exported {len(df)} records"
            
        except Exception as e:
            return None, f"Error exporting data: {str(e)}"
    
    def delete_attendance_record(self, index):
        """Delete a specific attendance record"""
        try:
            df = self.get_attendance_data()
            
            if df.empty or index >= len(df):
                return False, "Invalid record index"
            
            # Drop the record at the specified index
            df = df.drop(df.index[index])
            
            # Save updated data
            df.to_csv(self.csv_file, index=False)
            
            return True, "Record deleted successfully"
            
        except Exception as e:
            return False, f"Error deleting record: {str(e)}"
    
    def update_attendance_record(self, index, new_status):
        """Update the status of a specific attendance record"""
        try:
            df = self.get_attendance_data()
            
            if df.empty or index >= len(df):
                return False, "Invalid record index"
            
            # Update the status
            df.iloc[index, df.columns.get_loc('Status')] = new_status
            
            # Save updated data
            df.to_csv(self.csv_file, index=False)
            
            return True, f"Record updated to '{new_status}'"
            
        except Exception as e:
            return False, f"Error updating record: {str(e)}"
    
    def clear_all_attendance(self):
        """Clear all attendance records (use with caution)"""
        try:
            df = pd.DataFrame(columns=['Name', 'Date', 'Time', 'Status'])
            df.to_csv(self.csv_file, index=False)
            
            return True, "All attendance records cleared"
            
        except Exception as e:
            return False, f"Error clearing records: {str(e)}"
    
    def get_monthly_report(self, month, year):
        """Get attendance report for a specific month"""
        try:
            df = self.get_attendance_data()
            
            if df.empty:
                return pd.DataFrame()
            
            # Convert Date column to datetime for filtering
            df['Date'] = pd.to_datetime(df['Date'])
            
            # Filter by month and year
            filtered_df = df[
                (df['Date'].dt.month == month) & 
                (df['Date'].dt.year == year)
            ]
            
            # Convert Date back to string format
            filtered_df['Date'] = filtered_df['Date'].dt.strftime('%Y-%m-%d')
            
            return filtered_df
            
        except Exception as e:
            st.error(f"Error generating monthly report: {str(e)}")
            return pd.DataFrame()
    
    def get_attendance_statistics(self):
        """Get detailed attendance statistics"""
        try:
            df = self.get_attendance_data()
            
            if df.empty:
                return {}
            
            # Convert Date to datetime for analysis
            df['Date'] = pd.to_datetime(df['Date'])
            
            stats = {
                'total_days': df['Date'].dt.date.nunique(),
                'total_attendances': len(df),
                'unique_people': df['Name'].nunique(),
                'average_daily_attendance': len(df) / max(df['Date'].dt.date.nunique(), 1),
                'most_frequent_attendee': df['Name'].mode().iloc[0] if not df.empty else None,
                'attendance_by_day': df.groupby(df['Date'].dt.day_name())['Name'].count().to_dict(),
                'attendance_by_month': df.groupby(df['Date'].dt.month_name())['Name'].count().to_dict()
            }
            
            return stats
            
        except Exception as e:
            st.error(f"Error generating statistics: {str(e)}")
            return {}