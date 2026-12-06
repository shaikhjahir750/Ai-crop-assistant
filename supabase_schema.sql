-- ==============================================================================
-- SUPABASE DATABASE SCHEMA FOR AI CROP ASSISTANT
-- ==============================================================================

-- 1. DROP EXISTING TABLES (Caution: This will delete existing table data if rerun)
DROP TABLE IF EXISTS crop_disease_analysis CASCADE;
DROP TABLE IF EXISTS pest_detection_outbreak CASCADE;
DROP TABLE IF EXISTS crop_recommendations CASCADE;
DROP TABLE IF EXISTS analysis_results CASCADE; -- Drops the old unified table if it exists
DROP TABLE IF EXISTS system_admins CASCADE;
DROP TABLE IF EXISTS users CASCADE;

-- ==============================================================================
-- 2. CORE USER & ADMIN TABLES
-- ==============================================================================

-- Users Table
-- Stores standard user information including state and district.
CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(255) NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    state VARCHAR(100),
    district VARCHAR(100),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- System Admins Table
-- Stores admin specific privileges and assignments
CREATE TABLE system_admins (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    role VARCHAR(50) DEFAULT 'super_admin',
    assigned_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- ==============================================================================
-- 3. MODEL-SPECIFIC ANALYSIS TABLES
-- ==============================================================================

-- Table A: Crop & Vegetable Disease Analysis
-- Stores YOLO disease detections, severity levels, and AI recommendations
CREATE TABLE crop_disease_analysis (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    image_url TEXT,                        -- Supabase Storage public image URL
    disease_name VARCHAR(255) NOT NULL,    -- Detected disease or 'Healthy'
    confidence NUMERIC(5, 4),              -- Model confidence score (e.g. 0.9452)
    severity VARCHAR(50),                  -- 'Low', 'Medium', 'High'
    ai_recommendation TEXT,                -- AI & static advisory advice
    raw_results JSONB,                     -- Bounding boxes, coordinates, classes
    is_validated BOOLEAN DEFAULT FALSE,    -- Validation status by Admin
    admin_notes TEXT,                      -- Notes added by Admin
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Table B: Pest Detection & Outbreak Monitoring
-- Stores pest counts, outbreak status vs threshold, and pest breakdown
CREATE TABLE pest_detection_outbreak (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    image_url TEXT,                        -- Supabase Storage public image URL
    pest_count INT DEFAULT 0,              -- Total count of detected pests
    outbreak_declared BOOLEAN DEFAULT FALSE,-- TRUE if pest_count >= threshold
    outbreak_threshold INT DEFAULT 5,      -- Threshold value used for the evaluation
    detected_pests JSONB,                  -- Individual pest counts (e.g. {"aphid": 3, "locust": 2})
    advisory_notes TEXT,                   -- Pest management advice / pesticide recommendations
    raw_results JSONB,                     -- YOLO bounding boxes and detection data
    is_validated BOOLEAN DEFAULT FALSE,    -- Validation status by Admin
    admin_notes TEXT,                      -- Notes added by Admin
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Table C: Crop Recommendation
-- Stores soil NPK, pH, climate data, and recommended crops
CREATE TABLE crop_recommendations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    nitrogen NUMERIC(6, 2) NOT NULL,       -- Soil Nitrogen (mg/kg)
    phosphorus NUMERIC(6, 2) NOT NULL,     -- Soil Phosphorus (mg/kg)
    potassium NUMERIC(6, 2) NOT NULL,      -- Soil Potassium (mg/kg)
    soil_ph NUMERIC(4, 2) NOT NULL,        -- Soil pH value
    temperature NUMERIC(5, 2),             -- Temperature in °C
    humidity NUMERIC(5, 2),                -- Relative humidity %
    rainfall NUMERIC(6, 2),                -- Rainfall in mm
    city_or_location VARCHAR(150),         -- Entered/geocoded location
    recommended_crop VARCHAR(100) NOT NULL,-- Recommended crop name (e.g. 'rice', 'maize')
    confidence NUMERIC(5, 4),              -- Prediction probability (0-1)
    fertilizer_recommendation TEXT,        -- Customized fertilizer recommendations
    cultivation_tips TEXT,                 -- Cultivation and management tips
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for efficient queries
CREATE INDEX idx_crop_disease_user ON crop_disease_analysis(user_id);
CREATE INDEX idx_pest_detection_user ON pest_detection_outbreak(user_id);
CREATE INDEX idx_crop_rec_user ON crop_recommendations(user_id);

-- ==============================================================================
-- 4. SUPABASE STORAGE (BUCKETS & POLICIES)
-- ==============================================================================

-- Note on Deleting Storage Buckets:
-- Direct SQL "DELETE FROM storage.objects" or "DELETE FROM storage.buckets" is blocked
-- by Supabase (ERROR 42501: storage.protect_delete()) to prevent orphaned files.
-- If you need to completely delete/empty an existing bucket, do it via:
-- Supabase Dashboard -> Storage -> Click "..." next to the bucket -> "Delete Bucket".

-- Ensure the 'images' bucket exists and is set to public:
INSERT INTO storage.buckets (id, name, public)
VALUES ('images', 'images', true)
ON CONFLICT (id) DO UPDATE SET public = true;

-- Clean up any existing storage policies for 'images' to avoid duplicate policy errors
DROP POLICY IF EXISTS "Public Access" ON storage.objects;
DROP POLICY IF EXISTS "Allow Uploads" ON storage.objects;
DROP POLICY IF EXISTS "Allow Updates" ON storage.objects;
DROP POLICY IF EXISTS "Allow Deletes" ON storage.objects;

-- Allow public read access to all images in the bucket
CREATE POLICY "Public Access" 
ON storage.objects FOR SELECT 
USING ( bucket_id = 'images' );

-- Allow uploads to the 'images' bucket (works with anon public key or authenticated)
CREATE POLICY "Allow Uploads" 
ON storage.objects FOR INSERT 
WITH CHECK ( bucket_id = 'images' );

-- Allow update & delete access if needed
CREATE POLICY "Allow Updates" 
ON storage.objects FOR UPDATE 
USING ( bucket_id = 'images' );

CREATE POLICY "Allow Deletes" 
ON storage.objects FOR DELETE 
USING ( bucket_id = 'images' );
