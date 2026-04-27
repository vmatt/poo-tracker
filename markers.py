import cv2
import numpy as np
from cv2 import aruco


def generate_markers(size=100, with_border=True):
    """
    Generate small ArUco markers
    size: marker size in pixels (default 100, can be 50-150)
    with_border: add white border for easier cutting
    """
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

    marker_ids = [0, 1, 2, 3]
    marker_names = ['Top-Left', 'Top-Right', 'Bottom-Right', 'Bottom-Left']

    for marker_id, name in zip(marker_ids, marker_names):
        # Generate marker
        marker_img = aruco.generateImageMarker(aruco_dict, marker_id, size)

        if with_border:
            # Add white border for easier cutting
            border_size = 20
            bordered = np.ones((size + 2 * border_size, size + 2 * border_size), dtype=np.uint8) * 255
            bordered[border_size:border_size + size, border_size:border_size + size] = marker_img
            marker_img = bordered

        filename = f'marker_{marker_id}_{name.replace("-", "_")}.png'
        cv2.imwrite(filename, marker_img)
        print(f"✓ Generated {filename} ({marker_img.shape[0]}x{marker_img.shape[1]} pixels)")

    # Create a single sheet with all 4 markers
    create_marker_sheet(marker_ids, marker_names, size, with_border)

    print(f"\n📄 Print 'markers_sheet.png' and cut out the 4 small squares")
    print(f"📍 Tape them at the 4 corners of your spreadsheet (outside the table)")


def create_marker_sheet(marker_ids, marker_names, size=100, with_border=True):
    """
    Create a printable A4 sheet filled with multiple sets of 4 markers.
    """
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

    # A4 size at 300 DPI
    sheet_height = 3508
    sheet_width = 2480
    sheet = np.ones((sheet_height, sheet_width, 3), dtype=np.uint8) * 255

    border_size = 20 if with_border else 0
    marker_with_border = size + 2 * border_size
    inner_spacing = 20
    set_width = 2 * marker_with_border + inner_spacing
    set_height = 2 * marker_with_border + inner_spacing
    set_spacing = 60

    margin = 100
    usable_width = sheet_width - 2 * margin
    usable_height = sheet_height - 2 * margin - 150

    cols = usable_width // (set_width + set_spacing)
    rows = usable_height // (set_height + set_spacing)

    total_grid_width = cols * set_width + (cols - 1) * set_spacing
    start_x = (sheet_width - total_grid_width) // 2
    start_y = 200

    cv2.putText(sheet, f"ArUco Markers - {cols * rows} sets of 4 markers",
                (margin, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(sheet, "Cut along dashed lines. Each set: TL(0), TR(1), BR(2), BL(3)",
                (margin, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 2)

    markers = {}
    for i in range(4):
        marker = aruco.generateImageMarker(aruco_dict, i, size)
        if with_border:
            bordered = np.ones((marker_with_border, marker_with_border), dtype=np.uint8) * 255
            bordered[border_size:border_size + size, border_size:border_size + size] = marker
            marker = bordered
        markers[i] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

    for row in range(rows):
        for col in range(cols):
            set_x = start_x + col * (set_width + set_spacing)
            set_y = start_y + row * (set_height + set_spacing)

            draw_dashed_rect(sheet, set_x - 10, set_y - 10,
                             set_width + 20, set_height + 20, (150, 150, 150), 1)

            positions = [
                (0, 0, 0), (1, 1, 0), (2, 1, 1), (3, 0, 1),
            ]

            for marker_id, mx, my in positions:
                px = set_x + mx * (marker_with_border + inner_spacing)
                py = set_y + my * (marker_with_border + inner_spacing)
                sheet[py:py + marker_with_border, px:px + marker_with_border] = markers[marker_id]
                cv2.putText(sheet, str(marker_id),
                            (px + marker_with_border - 25, py + marker_with_border - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

    footer_y = sheet_height - 80
    cv2.putText(sheet, "Place markers at corners: 0=Top-Left, 1=Top-Right, 2=Bottom-Right, 3=Bottom-Left",
                (margin, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    cv2.imwrite('markers_sheet.png', sheet)
    print(f"✓ Created markers_sheet.png with {cols * rows} complete sets ({cols}x{rows} grid)")


def draw_dashed_rect(img, x, y, w, h, color, thickness):
    """Draw a dashed rectangle"""
    dash_length = 15
    gap = 8

    for offset in range(0, w, dash_length + gap):
        end = min(offset + dash_length, w)
        cv2.line(img, (x + offset, y), (x + end, y), color, thickness)
        cv2.line(img, (x + offset, y + h), (x + end, y + h), color, thickness)

    for offset in range(0, h, dash_length + gap):
        end = min(offset + dash_length, h)
        cv2.line(img, (x, y + offset), (x, y + end), color, thickness)
        cv2.line(img, (x + w, y + offset), (x + w, y + end), color, thickness)


def detect_and_correct_perspective(image_path, debug=True, min_marker_size=20):
    """
    Detect ArUco markers and correct perspective
    """
    img = cv2.imread(image_path)

    if img is None:
        print(f"❌ Error: Could not load image {image_path}")
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    parameters = aruco.DetectorParameters()
    parameters.adaptiveThreshWinSizeMin = 3
    parameters.adaptiveThreshWinSizeMax = 23
    parameters.minMarkerPerimeterRate = 0.01
    parameters.maxMarkerPerimeterRate = 4.0

    detector = aruco.ArucoDetector(aruco_dict, parameters)
    corners, ids, rejected = detector.detectMarkers(gray)

    if ids is None or len(ids) < 4:
        print(f"❌ Found only {len(ids) if ids is not None else 0} markers. Need all 4.")
        if debug and ids is not None:
            debug_img = img.copy()
            aruco.drawDetectedMarkers(debug_img, corners, ids)
            if len(rejected) > 0:
                for rejected_marker in rejected:
                    pts = rejected_marker.reshape((-1, 1, 2)).astype(np.int32)
                    cv2.polylines(debug_img, [pts], True, (0, 0, 255), 2)
            cv2.imwrite('debug_markers.jpg', debug_img)
        return None

    print(f"✓ Detected {len(ids)} markers")

    marker_centers = {}
    marker_sizes = {}

    for i, marker_id in enumerate(ids.flatten()):
        corner = corners[i][0]
        center = np.mean(corner, axis=0)
        width = np.linalg.norm(corner[1] - corner[0])
        height = np.linalg.norm(corner[2] - corner[1])
        avg_size = (width + height) / 2
        marker_centers[marker_id] = center
        marker_sizes[marker_id] = avg_size
        print(f"  Marker {marker_id}: center={center.astype(int)}, size={avg_size:.1f}px")

    required_ids = [0, 1, 2, 3]
    if not all(mid in marker_centers for mid in required_ids):
        print(f"❌ Missing required markers. Found: {list(marker_centers.keys())}, Need: {required_ids}")
        return None

    pts_src = np.array([
        marker_centers[0], marker_centers[1], marker_centers[2], marker_centers[3]
    ], dtype=np.float32)

    top_width = np.linalg.norm(pts_src[1] - pts_src[0])
    bottom_width = np.linalg.norm(pts_src[2] - pts_src[3])
    left_height = np.linalg.norm(pts_src[3] - pts_src[0])
    right_height = np.linalg.norm(pts_src[2] - pts_src[1])

    avg_width = int((top_width + bottom_width) / 2)
    avg_height = int((left_height + right_height) / 2)

    margin = 50
    output_width = avg_width + 2 * margin
    output_height = avg_height + 2 * margin

    print(f"  Output dimensions: {output_width}x{output_height} pixels")

    pts_dst = np.array([
        [margin, margin],
        [output_width - margin, margin],
        [output_width - margin, output_height - margin],
        [margin, output_height - margin]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
    corrected = cv2.warpPerspective(img, matrix, (output_width, output_height))

    if debug:
        debug_img = img.copy()
        aruco.drawDetectedMarkers(debug_img, corners, ids)
        for i in range(4):
            pt1 = tuple(pts_src[i].astype(int))
            pt2 = tuple(pts_src[(i + 1) % 4].astype(int))
            cv2.line(debug_img, pt1, pt2, (0, 255, 0), 3)
        for marker_id, center in marker_centers.items():
            cv2.circle(debug_img, tuple(center.astype(int)), 10, (0, 0, 255), -1)
            cv2.putText(debug_img, f"ID:{marker_id}",
                        tuple((center + 20).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.imwrite('debug_markers_detected.jpg', debug_img)
        cv2.imwrite('corrected_perspective.jpg', corrected)
        print("✓ Saved debug images")

    # Transform marker centers to the new coordinate system
    transformed_centers = {}
    for marker_id, center in marker_centers.items():
        pt = np.array([[center]], dtype=np.float32)
        transformed_pt = cv2.perspectiveTransform(pt, matrix)
        transformed_centers[marker_id] = transformed_pt[0][0]

    return corrected, transformed_centers


def sample_pixels_along_line(img, pt1, pt2, num_samples=100):
    """
    Sample pixels along a line between two points.
    Returns array of pixel values.
    """
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    
    height, width = img.shape[:2]
    pixels = []
    
    for i in range(num_samples):
        t = i / (num_samples - 1) if num_samples > 1 else 0
        x = int(x1 + t * (x2 - x1))
        y = int(y1 + t * (y2 - y1))
        
        # Ensure within bounds
        if 0 <= x < width and 0 <= y < height:
            pixels.append(img[y, x])
    
    return np.array(pixels) if pixels else np.array([])


def normalize_exposure(img, marker_centers, target_white=255, aggressive=True, white_floor=160):
    """
    Normalize image exposure by sampling pixels along the lines between ArUco markers.
    
    The green lines drawn between markers in debug_markers_detected.jpg represent
    the edges of the document. We sample pixels along these 4 edges to determine
    the current "white" level of the paper.
    
    Uses linear brightness/contrast adjustment to make white areas truly white,
    with optional aggressive mode that pushes light pixels to pure white.
    
    Args:
        img: Input BGR image
        marker_centers: Dict of marker_id -> (x, y) center coordinates
        target_white: Target brightness for white areas (default 255)
        aggressive: If True, push light pixels to white (default True)
        white_floor: In aggressive mode, pixels above this grayscale value 
                     become pure white (default 180)
    
    Returns:
        Exposure-corrected image
    """
    is_color = len(img.shape) == 3
    working_img = img.copy() if is_color else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    height, width = working_img.shape[:2]
    
    # Markers: 0=TL, 1=TR, 2=BR, 3=BL
    if not all(mid in marker_centers for mid in [0, 1, 2, 3]):
        print("  Warning: Not all markers found, skipping exposure correction")
        return img
    
    tl = marker_centers[0]
    tr = marker_centers[1]
    br = marker_centers[2]
    bl = marker_centers[3]
    
    # Sample pixels along the 4 edges between markers
    # These are the green lines drawn in debug_markers_detected.jpg
    gray = to_grayscale(working_img)
    edges = [(tl, tr, "top"), (tr, br, "right"), (br, bl, "bottom"), (bl, tl, "left")]
    
    debug_sample = working_img.copy()
    edge_samples = []
    for pt1, pt2, name in edges:
        samples = sample_pixels_along_line(gray, pt1, pt2, num_samples=200)
        if len(samples) > 0:
            edge_samples.extend(samples)
            cv2.line(debug_sample, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), (0, 255, 0), 3)
            print(f"    {name} edge: sampled {len(samples)} pixels, mean={np.mean(samples):.1f}")
    cv2.imwrite('debug_sample_region.jpg', debug_sample)
    
    if not edge_samples:
        print("  Warning: Could not sample edge pixels, skipping exposure correction")
        return img
    
    edge_samples = np.array(edge_samples)
    
    # Get the brightest pixels (top 20%) as "white" reference
    threshold = np.percentile(edge_samples, 80)
    white_pixels = edge_samples[edge_samples >= threshold]
    
    if len(white_pixels) == 0:
        print("  Warning: No white pixels found, skipping exposure correction")
        return img
    
    current_white = np.mean(white_pixels)
    print(f"  Current white level: {current_white:.1f}, target: {target_white}")
    
    if current_white < 30:
        print("  Warning: Image too dark, skipping exposure correction")
        return img
    
    if current_white >= target_white - 5:
        print("  Image already properly exposed, no correction needed")
        return img
    
    # Simple linear scaling: multiply all pixels so that current_white becomes target_white
    # scale = target / current
    scale = target_white / current_white
    print(f"  Applying brightness scale: {scale:.3f}")
    
    # Apply scaling to all channels
    # Convert to float, scale, clip, convert back
    corrected = working_img.astype(np.float32) * scale
    corrected = np.clip(corrected, 0, 255).astype(np.uint8)
    
    if aggressive:
        # Simple and effective: any pixel above white_floor becomes pure white
        # This eliminates faint printed marks while preserving dark pen marks
        
        gray_temp = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
        white_mask = gray_temp > white_floor
        
        # Set all channels to 255 for pixels above the threshold
        corrected[white_mask] = [255, 255, 255]
        
        white_pixel_count = np.sum(white_mask)
        total_pixels = white_mask.size
        print(f"  Pushed {white_pixel_count} pixels ({100*white_pixel_count/total_pixels:.1f}%) above {white_floor} to pure white")
    
    # Verify the correction worked
    gray_corrected = to_grayscale(corrected)
    new_samples = [s for pt1, pt2, _ in edges 
                   for s in sample_pixels_along_line(gray_corrected, pt1, pt2, num_samples=200)]
    if new_samples:
        new_samples = np.array(new_samples)
        new_white = np.mean(new_samples[new_samples >= np.percentile(new_samples, 80)])
        print(f"  After correction: white level = {new_white:.1f}")
    
    # Save debug image
    cv2.imwrite('debug_exposure_corrected.jpg', corrected)
    print("  ✓ Saved exposure-corrected image to debug_exposure_corrected.jpg")
    
    return corrected if is_color else to_grayscale(corrected)


def detect_grid_lines(img):
    """Detect horizontal and vertical grid lines in the image."""
    gray = to_grayscale(img)

    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 5)

    height, width = binary.shape

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width // 10, 1))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)

    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, height // 10))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)

    h_projection = np.sum(horizontal, axis=1)
    h_threshold = np.max(h_projection) * 0.3
    h_lines = []
    in_line = False
    line_start = 0

    for i, val in enumerate(h_projection):
        if val > h_threshold and not in_line:
            in_line = True
            line_start = i
        elif val <= h_threshold and in_line:
            in_line = False
            h_lines.append((line_start + i) // 2)

    v_projection = np.sum(vertical, axis=0)
    v_threshold = np.max(v_projection) * 0.3
    v_lines = []
    in_line = False

    for i, val in enumerate(v_projection):
        if val > v_threshold and not in_line:
            in_line = True
            line_start = i
        elif val <= v_threshold and in_line:
            in_line = False
            v_lines.append((line_start + i) // 2)

    h_lines = merge_close_lines(h_lines, min_gap=10)
    v_lines = merge_close_lines(v_lines, min_gap=10)

    print(f"  Found {len(h_lines)} horizontal lines, {len(v_lines)} vertical lines")

    return h_lines, v_lines


def merge_close_lines(lines, min_gap=10):
    """Merge lines that are too close together"""
    if not lines:
        return []

    lines = sorted(lines)
    merged = [lines[0]]

    for line in lines[1:]:
        if line - merged[-1] > min_gap:
            merged.append(line)
        else:
            merged[-1] = (merged[-1] + line) // 2

    return merged


def extract_cells(img, h_lines, v_lines):
    """
    Extract individual cells from the grid.
    """
    cells = []

    for row_idx in range(len(h_lines) - 1):
        row_cells = []
        y1 = h_lines[row_idx]
        y2 = h_lines[row_idx + 1]

        for col_idx in range(len(v_lines) - 1):
            x1 = v_lines[col_idx]
            x2 = v_lines[col_idx + 1]

            padding = 3
            cell_img = img[y1 + padding:y2 - padding, x1 + padding:x2 - padding]

            row_cells.append({
                'image': cell_img,
                'bbox': (x1, y1, x2, y2),
                'row': row_idx,
                'col': col_idx
            })

        cells.append(row_cells)

    print(f"  Extracted {len(cells)} rows x {len(cells[0]) if cells else 0} columns")
    return cells


def to_grayscale(img):
    """Convert image to grayscale if needed."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img


def crop_margins(gray, margin_percent=0.15, min_size=3):
    """Crop margins from grayscale image. Returns None if too small."""
    height, width = gray.shape
    margin_y, margin_x = int(height * margin_percent), int(width * margin_percent)
    if height - 2 * margin_y < min_size or width - 2 * margin_x < min_size:
        return None
    return gray[margin_y:height - margin_y, margin_x:width - margin_x]


def detect_non_white_mark(cell, white_threshold=200, margin_percent=0.15):
    """Detect any non-white marks in a cell. Returns ratio of non-white pixels (0.0-1.0)."""
    cell_img = cell['image']
    if cell_img.size == 0 or cell_img.shape[0] < 5 or cell_img.shape[1] < 5:
        return 0.0
    
    gray = crop_margins(to_grayscale(cell_img), margin_percent)
    if gray is None:
        return 0.0
    
    return np.sum(gray < white_threshold) / gray.size if gray.size > 0 else 0.0


# =============================================================================
# GRID LAYOUT CONFIGURATION - UPDATED FOR HUNGARIAN DAYS
# =============================================================================

GRID_CONFIG = {
    # Grid structure (0-indexed rows):
    # Row 0: time (00-11) - first time block header
    # Row 1: symbols (triangles, circles)
    # Row 2: MARKS ← handwritten X marks go here
    # Row 3: time (12-23) - second time block header
    # Row 4: symbols
    # Row 5: MARKS ← handwritten X marks go here
    # Row 6: time (next day 00-11)
    # ... and so on (pattern repeats every 3 rows per time block)
    
    # Detection bounds - only process cells within these ranges (inclusive)
    'min_row': 2,              # Start at row 2 (first marks row)
    'max_row': 41,             # End at row 41 (last marks row for 7 days)
    
    # Physical columns: C0-C15 (16 columns total)
    # C0, C1: labels (ignore)
    # C2-C13: hour columns (12 hours: 00-11 or 12-23)
    # C14, C15: ignore
    'min_col': 2,              # Start at column 2 (hour 00:00/12:00)
    'max_col': 13,             # End at column 13 (hour 11:00/23:00)
    
    # First marks row is row 2, then every 3 rows after that
    # Marks rows: 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41
    'first_marks_row': 2,
    'marks_row_interval': 3,  # marks rows are 2, 5, 8, 11, ...
    
    # Each day has 2 marks rows (one for 00-11, one for 12-23)
    'marks_rows_per_day': 2,

    # Column mapping: each physical column = 1 hour
    # Column 2 = hour 0 (00:00 or 12:00 depending on row)
    # Column 3 = hour 1 (01:00 or 13:00)
    # ...
    # Column 13 = hour 11 (11:00 or 23:00)
    'hour_start_col': 2,       # Hours start at column 2
    
    # Each hour cell is divided into 4 virtual sub-columns
    'sub_cols_per_hour': 4,
    
    # Sub-column types (left to right within each hour cell)
    # These are independent attributes that can each be marked
    'sub_col_names': ['pee', 'poo', 'small', 'big'],

    # Time configuration
    'hours_per_time_block': 12,  # 12 hours per block (00-11 or 12-23)

    'days': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'],
}


def is_within_bounds(row_idx, col_idx, config=GRID_CONFIG):
    """
    Check if a cell is within the detection bounds.
    """
    return (config['min_row'] <= row_idx <= config['max_row'] and
            config['min_col'] <= col_idx <= config['max_col'])


def get_marks_row_index(row_idx, config=GRID_CONFIG):
    """Get sequential index of marks row (0, 1, 2...) or -1 if not a marks row."""
    if (row_idx < config['first_marks_row'] or 
        row_idx < config['min_row'] or row_idx > config['max_row']):
        return -1
    offset = row_idx - config['first_marks_row']
    return offset // config['marks_row_interval'] if offset % config['marks_row_interval'] == 0 else -1


def is_marks_row(row_idx, config=GRID_CONFIG):
    """Check if this row is a marks row."""
    return get_marks_row_index(row_idx, config) >= 0


def get_day_from_row(row_idx, config=GRID_CONFIG):
    """Determine which day this marks row belongs to. Each day has 2 marks rows."""
    marks_idx = get_marks_row_index(row_idx, config)
    if marks_idx < 0:
        return None
    day_idx = marks_idx // config['marks_rows_per_day']
    return config['days'][day_idx] if day_idx < len(config['days']) else None


def get_time_block_within_day(row_idx, config=GRID_CONFIG):
    """
    Get which time block within the day (0 = morning 00-11, 1 = afternoon 12-23)
    """
    marks_idx = get_marks_row_index(row_idx, config)
    if marks_idx < 0:
        return -1
    
    return marks_idx % config['marks_rows_per_day']


def get_hour_from_col(col_idx, row_idx, config=GRID_CONFIG):
    """
    Given a physical column index and row index, determine the hour.
    
    Physical columns C2-C13 map to hours 0-11 within the time block.
    The time block (morning 00-11 or afternoon 12-23) is determined by the row.

    Returns: hour_str (e.g., "00:00", "13:00") or None
    """
    if col_idx < config['hour_start_col'] or col_idx > config['max_col']:
        return None

    # Hour within this time block (0-11)
    hour_in_block = col_idx - config['hour_start_col']

    if hour_in_block >= config['hours_per_time_block']:
        return None

    # Determine if this is morning (00-11) or afternoon (12-23) block
    time_block = get_time_block_within_day(row_idx, config)

    if time_block == 0:
        actual_hour = hour_in_block  # 00-11
    elif time_block == 1:
        actual_hour = 12 + hour_in_block  # 12-23
    else:
        return None

    if not (0 <= actual_hour < 24):
        return None

    return f"{actual_hour:02d}:00"


def detect_sub_column_marks(cell, config=GRID_CONFIG, white_threshold=180, margin_percent=0.15, 
                            min_dark_value=120, contrast_ratio=0.6):
    """Divide cell into 4 sub-columns and detect marks in each. Returns dict of scores."""
    cell_img = cell['image']
    sub_col_names = config['sub_col_names']
    results = {name: 0.0 for name in sub_col_names}
    
    if cell_img.size == 0 or cell_img.shape[0] < 5 or cell_img.shape[1] < 5:
        return results
    
    gray = to_grayscale(cell_img)
    height, width = gray.shape
    margin_y = int(height * margin_percent)
    if height - 2 * margin_y < 3:
        return results
    
    sub_col_width = width // len(sub_col_names)
    
    for i, name in enumerate(sub_col_names):
        x1 = i * sub_col_width
        x2 = (i + 1) * sub_col_width if i < len(sub_col_names) - 1 else width
        margin_x = int((x2 - x1) * margin_percent)
        
        if x2 - x1 - 2 * margin_x < 2:
            continue
        
        region = gray[margin_y:height - margin_y, x1 + margin_x:x2 - margin_x]
        if region.size == 0:
            continue
        
        threshold = min(white_threshold, np.median(region) * contrast_ratio, min_dark_value)
        results[name] = np.sum(region < threshold) / region.size
    
    return results


def map_cells_to_schedule(cells, mark_threshold=0.20, config=GRID_CONFIG):
    """
    Map detected marks to a baby schedule format.

    Only processes marks rows (row 3, 6, 9, 12, ... - every 3rd row starting from row 3).
    Each physical cell (hour) is divided into 4 sub-columns: pee, poo, small, big.
    """
    results = {
        'grid_size': (len(cells), len(cells[0]) if cells else 0),
        'marks': [],
        'entries': [],
        'by_day': {},
        'by_hour': {},
        'debug_info': [],
        'sub_col_detections': []  # Detailed sub-column detection info
    }

    marks_rows_found = []

    for row_idx, row in enumerate(cells):
        if not is_marks_row(row_idx, config):
            continue

        marks_rows_found.append(row_idx)
        day = get_day_from_row(row_idx, config)

        for col_idx, cell in enumerate(row):
            # Skip columns outside detection bounds
            if col_idx < config['min_col'] or col_idx > config['max_col']:
                continue

            # Get hour for this column
            hour = get_hour_from_col(col_idx, row_idx, config)
            
            # Detect marks in each sub-column
            sub_col_scores = detect_sub_column_marks(cell, config)
            
            # Overall cell score
            overall_score = detect_non_white_mark(cell)

            results['debug_info'].append({
                'row': row_idx, 'col': col_idx, 'score': overall_score,
                'sub_scores': sub_col_scores, 'day': day, 'hour': hour
            })

            detected_attributes = [attr for attr, score in sub_col_scores.items() if score >= mark_threshold]

            if detected_attributes:
                mark_info = {
                    'row': row_idx, 'col': col_idx, 'score': overall_score,
                    'sub_scores': sub_col_scores, 'bbox': cell['bbox'],
                    'hour': hour, 'attributes': detected_attributes, 'day': day
                }
                results['marks'].append(mark_info)

                if day not in results['by_day']:
                    results['by_day'][day] = []
                results['by_day'][day].append(mark_info)

                if day and hour:
                    results['entries'].append({
                        'day': day, 'hour': hour,
                        'pee': 'pee' in detected_attributes,
                        'poo': 'poo' in detected_attributes,
                        'small': 'small' in detected_attributes,
                        'big': 'big' in detected_attributes,
                        'confidence': overall_score
                    })

    print(f"  Marks rows analyzed: {marks_rows_found}")
    print(f"  Detected {len(results['marks'])} cells with marks above threshold {mark_threshold}")
    print(f"  Parsed {len(results['entries'])} valid entries")

    print("\n  Summary by day:")
    for day in config['days']:
        if day in results['by_day']:
            day_marks = results['by_day'][day]
            attr_counts = {attr: sum(1 for m in day_marks if attr in m.get('attributes', [])) 
                          for attr in ['pee', 'poo', 'small', 'big']}
            print(f"    {day}: {len(day_marks)} cells - " + ' '.join(f"{k}:{v}" for k, v in attr_counts.items()))

    return results


def visualize_all_debug(img, h_lines, v_lines, cells, results, output_path='debug_full.jpg', config=GRID_CONFIG, scale_factor=2.0, mark_threshold=0.10):
    """
    Create a comprehensive debug visualization with ALL information:
    - Grid lines with row/column indices
    - Marks rows highlighted
    - Column type labels (hour, pee/poo, small/large)
    - Detected marks with scores and type info
    - Legend
    
    scale_factor: multiply image size for better text readability (default 2.0)
    """
    # Scale up the image for better readability
    orig_height, orig_width = img.shape[:2]
    new_width = int(orig_width * scale_factor)
    new_height = int(orig_height * scale_factor)
    scaled_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    
    # Add extra space at the bottom for the legend
    legend_height = int(130 * scale_factor)
    total_height = new_height + legend_height
    
    # Create extended canvas with white background for legend area
    vis_img = np.ones((total_height, new_width, 3), dtype=np.uint8) * 255
    vis_img[:new_height, :] = scaled_img
    
    # Scale the grid lines
    h_lines_scaled = [int(y * scale_factor) for y in h_lines]
    v_lines_scaled = [int(x * scale_factor) for x in v_lines]
    
    height, width = new_height, new_width  # Use scaled image dimensions for drawing
    
    # Color scheme for different attributes
    attr_colors = {
        'pee': (0, 255, 255),    # Yellow
        'poo': (139, 90, 43),    # Brown
        'small': (255, 200, 100),  # Light blue
        'big': (255, 100, 100),    # Blue
    }
    
    # Font scale factor for text
    font_scale = scale_factor * 0.5
    thickness = max(1, int(scale_factor))
    
    # 1. First, highlight hour columns with alternating background colors
    hour_colors = [
        (255, 245, 230),  # Light orange/peach for even hours
        (230, 245, 255),  # Light blue for odd hours
    ]
    
    for col_idx in range(len(v_lines_scaled) - 1):
        if config['min_col'] <= col_idx <= config['max_col']:
            hour_in_block = col_idx - config['hour_start_col']
            
            if 0 <= hour_in_block < config['hours_per_time_block']:
                x1 = v_lines_scaled[col_idx]
                x2 = v_lines_scaled[col_idx + 1]
                color = hour_colors[hour_in_block % 2]
                
                overlay = vis_img.copy()
                cv2.rectangle(overlay, (x1, 0), (x2, height), color, -1)
                cv2.addWeighted(overlay, 0.3, vis_img, 0.7, 0, vis_img)
    
    # 2. Highlight marks rows with light green background (on top of hour colors)
    for row_idx in range(len(h_lines_scaled) - 1):
        if is_marks_row(row_idx, config):
            y1 = h_lines_scaled[row_idx]
            y2 = h_lines_scaled[row_idx + 1]
            overlay = vis_img.copy()
            cv2.rectangle(overlay, (0, y1), (width, y2), (200, 255, 200), -1)  # Light green
            cv2.addWeighted(overlay, 0.25, vis_img, 0.75, 0, vis_img)
    
    # 3. Draw all horizontal lines with row indices
    for i, y in enumerate(h_lines_scaled):
        # Draw the line
        line_color = (100, 100, 100) if is_marks_row(i, config) else (200, 200, 200)
        cv2.line(vis_img, (0, y), (width, y), line_color, thickness)
        
        # Row index label on the left margin
        label = f"R{i}"
        if is_marks_row(i, config):
            day = get_day_from_row(i, config)
            time_block = get_time_block_within_day(i, config)
            time_label = "00-11" if time_block == 0 else "12-23"
            label = f"R{i} MARKS {day or ''} {time_label}"
            cv2.putText(vis_img, label, (5, y + int(20 * scale_factor)), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, (0, 128, 0), thickness)
        else:
            cv2.putText(vis_img, label, (5, y + int(15 * scale_factor)), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.6, (0, 0, 255), thickness)
    
    # 4. Draw all vertical lines
    for i, x in enumerate(v_lines_scaled):
        # Thicker line at hour column boundaries (C2 and C14)
        if i == config['min_col'] or i == config['max_col'] + 1:
            cv2.line(vis_img, (x, 0), (x, height), (100, 100, 100), thickness + 1)
        else:
            cv2.line(vis_img, (x, 0), (x, height), (200, 200, 200), thickness)
    
    # 5. Draw column labels (C0, C1, ...) and hour info
    sub_col_names = config['sub_col_names']  # ['pee', 'poo', 'small', 'big']
    
    for i in range(len(v_lines_scaled) - 1):
        x1 = v_lines_scaled[i]
        x2 = v_lines_scaled[i + 1]
        cell_center_x = x1 + (x2 - x1) // 2
        cell_width = x2 - x1
        
        # Column index at the top
        cv2.putText(vis_img, f"C{i}", (cell_center_x - int(8 * scale_factor), int(12 * scale_factor)), 
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.35, (255, 0, 0), thickness)
        
        # For hour columns (C2-C13), show hour and sub-column labels
        if config['min_col'] <= i <= config['max_col']:
            hour_in_block = i - config['hour_start_col']
            
            # Hour label
            hour_label = f"H{hour_in_block:02d}"
            cv2.putText(vis_img, hour_label, (cell_center_x - int(10 * scale_factor), int(26 * scale_factor)), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.4, (0, 100, 0), thickness)
            
            # Draw sub-column dividers and labels within the cell
            sub_col_width = cell_width // len(sub_col_names)
            for j, sub_name in enumerate(sub_col_names):
                sub_x = x1 + j * sub_col_width
                
                # Draw light vertical line for sub-column divider (only in header area)
                if j > 0:
                    cv2.line(vis_img, (sub_x, int(30 * scale_factor)), (sub_x, int(50 * scale_factor)), 
                             (180, 180, 180), 1)
                
                # Sub-column label (abbreviated)
                abbrev = sub_name[0].upper()  # P, P, S, B
                label_x = sub_x + sub_col_width // 2 - int(4 * scale_factor)
                cv2.putText(vis_img, abbrev, (label_x, int(42 * scale_factor)), 
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.3, attr_colors.get(sub_name, (128, 128, 128)), thickness)
    
    # 6. Draw cell analysis for marks rows with sub-column visualization
    sub_col_names = config['sub_col_names']
    
    for row_idx, row in enumerate(cells):
        if not is_marks_row(row_idx, config):
            continue
        
        for col_idx, cell in enumerate(row):
            cell_img = cell['image']
            if cell_img.size == 0:
                continue
            
            # Scale the bounding box
            x1, y1, x2, y2 = cell['bbox']
            x1_s, y1_s = int(x1 * scale_factor), int(y1 * scale_factor)
            x2_s, y2_s = int(x2 * scale_factor), int(y2 * scale_factor)
            cell_width_s = x2_s - x1_s
            
            # Skip columns outside detection bounds
            if col_idx < config['min_col'] or col_idx > config['max_col']:
                cv2.rectangle(vis_img, (x1_s, y1_s), (x2_s, y2_s), (180, 180, 180), thickness)
                continue
            
            # Get sub-column detection scores
            sub_col_scores = detect_sub_column_marks(cell, config)
            
            # Draw sub-column dividers within the cell
            sub_col_width_s = cell_width_s // len(sub_col_names)
            for j, sub_name in enumerate(sub_col_names):
                sub_x1 = x1_s + j * sub_col_width_s
                sub_x2 = x1_s + (j + 1) * sub_col_width_s if j < len(sub_col_names) - 1 else x2_s
                
                score = sub_col_scores.get(sub_name, 0)
                
                # Draw sub-column divider
                if j > 0:
                    cv2.line(vis_img, (sub_x1, y1_s), (sub_x1, y2_s), (200, 200, 200), 1)
                
                # Highlight detected sub-columns
                if score >= mark_threshold:
                    color = attr_colors.get(sub_name, (0, 255, 0))
                    # Fill sub-column with semi-transparent color
                    overlay = vis_img.copy()
                    cv2.rectangle(overlay, (sub_x1, y1_s), (sub_x2, y2_s), color, -1)
                    cv2.addWeighted(overlay, 0.4, vis_img, 0.6, 0, vis_img)
                    # Draw border
                    cv2.rectangle(vis_img, (sub_x1, y1_s), (sub_x2, y2_s), color, thickness)
                    # Show score
                    cv2.putText(vis_img, f"{score:.0%}", (sub_x1 + 1, y2_s - int(2 * scale_factor)),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.25, color, 1)
            
            # Draw overall cell border
            cv2.rectangle(vis_img, (x1_s, y1_s), (x2_s, y2_s), (150, 150, 150), thickness)
    
    # 7. Draw detected marks from results with additional info
    for mark in results['marks']:
        x1, y1, x2, y2 = mark['bbox']
        x1_s, y1_s = int(x1 * scale_factor), int(y1 * scale_factor)
        x2_s, y2_s = int(x2 * scale_factor), int(y2 * scale_factor)
        
        hour = mark.get('hour', '??')
        attributes = mark.get('attributes', [])
        
        # Draw a thicker border for cells with detections
        cv2.rectangle(vis_img, (x1_s-2, y1_s-2), (x2_s+2, y2_s+2), (0, 200, 0), thickness + 1)
        
        # Add label above the cell with hour and detected attributes
        if hour and attributes:
            attr_str = ''.join([a[0].upper() for a in attributes])  # e.g., "PS" for pee+small
            info_label = f"{hour[:2]}:{attr_str}"
            cv2.putText(vis_img, info_label, (x1_s, y1_s - int(4 * scale_factor)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.4, (0, 150, 0), thickness)
    
    # 8. Add legend at the bottom (in the extended area below the image)
    legend_y = new_height + int(10 * scale_factor)
    
    cv2.putText(vis_img, "LEGEND:", (10, legend_y + int(15 * scale_factor)), 
                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, (0, 0, 0), thickness)
    
    # Row info
    cv2.putText(vis_img, "Green rows = MARKS rows (where X marks are detected)", 
                (10, legend_y + int(35 * scale_factor)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, (0, 128, 0), thickness)
    
    # Column info
    cv2.putText(vis_img, "Columns: C0-C2=labels | C3+=hours (4 sub-cols each: Ps=pee-small, Pl=pee-large, Os=poo-small, Ol=poo-large)", 
                (10, legend_y + int(55 * scale_factor)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.6, (128, 0, 128), thickness)
    
    # Detection colors for attributes
    legend_x = 10
    box_size = int(20 * scale_factor)
    for attr_name, color in attr_colors.items():
        cv2.rectangle(vis_img, (legend_x, legend_y + int(70 * scale_factor)), 
                      (legend_x + box_size, legend_y + int(70 * scale_factor) + box_size), color, -1)
        cv2.putText(vis_img, attr_name, (legend_x + box_size + 5, legend_y + int(70 * scale_factor) + box_size - 2), 
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.6, (0, 0, 0), thickness)
        legend_x += int(100 * scale_factor)
    
    cv2.putText(vis_img, f"| Grid: {len(h_lines)-1} rows x {len(v_lines)-1} cols | Detected: {len(results['marks'])} marks", 
                (legend_x + int(30 * scale_factor), legend_y + int(70 * scale_factor) + box_size - 2), 
                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.6, (0, 0, 0), thickness)
    
    cv2.imwrite(output_path, vis_img)
    print(f"✓ Saved comprehensive debug visualization to {output_path}")
    print(f"  Grid: {len(h_lines)-1} rows × {len(v_lines)-1} columns")
    print(f"  Detected marks: {len(results['marks'])}")
    
    return vis_img


def save_results(results, output_file='baby_log_results.csv', config=GRID_CONFIG):
    """Save detection results to CSV file."""
    import csv

    day_order = config['days']
    sorted_entries = sorted(results['entries'],
        key=lambda x: (day_order.index(x['day']) if x['day'] in day_order else 7, x['hour']))

    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['day', 'hour', 'pee', 'poo', 'small', 'big', 'confidence'])
        for entry in sorted_entries:
            writer.writerow([entry['day'], entry['hour'],
                'X' if entry.get('pee') else '', 'X' if entry.get('poo') else '',
                'X' if entry.get('small') else '', 'X' if entry.get('big') else '',
                f"{entry['confidence']:.3f}"])
    print(f"✓ Saved {len(sorted_entries)} entries to {output_file}")

    summary_file = output_file.replace('.csv', '_summary.txt')
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("Baby Log Summary\n" + "=" * 50 + "\n\n")
        for day in config['days']:
            day_entries = [e for e in sorted_entries if e['day'] == day]
            if day_entries:
                f.write(f"{day}:\n")
                for hour in sorted(set(e['hour'] for e in day_entries)):
                    for e in [x for x in day_entries if x['hour'] == hour]:
                        attrs = [a for a in ['pee', 'poo', 'small', 'big'] if e.get(a)]
                        f.write(f"  {hour}: {', '.join(attrs)}\n")
                f.write("\n")
    print(f"✓ Saved summary to {summary_file}")

    raw_file = output_file.replace('.csv', '_raw.csv')
    with open(raw_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Row', 'Column', 'Day', 'Hour', 'Attributes', 'SubScores', 'Confidence'])
        for mark in sorted(results['marks'], key=lambda x: (x['row'], x['col'])):
            sub_scores_str = ' '.join(f"{k}:{v:.2f}" for k, v in mark.get('sub_scores', {}).items())
            writer.writerow([mark['row'], mark['col'], mark.get('day', ''), mark.get('hour', ''),
                ','.join(mark.get('attributes', [])), sub_scores_str, f"{mark['score']:.3f}"])
    print(f"✓ Saved raw grid data to {raw_file}")


def add_markers_to_pdf(input_pdf_path, output_pdf_path=None, marker_size=60, margin=20):
    """
    Add ArUco markers to the corners of each page in a PDF.
    
    Markers are placed at the 4 corners:
      0 = Top-Left, 1 = Top-Right, 2 = Bottom-Right, 3 = Bottom-Left
    
    Args:
        input_pdf_path: Path to the input PDF file
        output_pdf_path: Path for the output PDF (default: input_marked.pdf)
        marker_size: Size of each marker in points (1 point = 1/72 inch)
        margin: Margin from page edge in points
    """
    import io
    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    from PIL import Image

    if output_pdf_path is None:
        base = input_pdf_path.rsplit('.', 1)[0]
        output_pdf_path = f"{base}_marked.pdf"

    # Generate the 4 ArUco marker images in memory
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    marker_imgs = {}
    for marker_id in range(4):
        img = aruco.generateImageMarker(aruco_dict, marker_id, marker_size * 4)
        # Convert grayscale to RGB PIL image
        pil_img = Image.fromarray(img).convert('RGB')
        buf = io.BytesIO()
        pil_img.save(buf, format='PNG')
        buf.seek(0)
        marker_imgs[marker_id] = buf

    reader = PdfReader(input_pdf_path)
    writer = PdfWriter()

    print(f"  Adding markers to {len(reader.pages)} page(s)...")

    for page_num, page in enumerate(reader.pages):
        page_width = float(page.mediabox.width)
        page_height = float(page.mediabox.height)

        # Create an overlay PDF page with markers using reportlab
        overlay_buf = io.BytesIO()
        c = canvas.Canvas(overlay_buf, pagesize=(page_width, page_height))

        # Marker positions (x, y) in PDF points — origin is bottom-left in reportlab
        # marker 0 = Top-Left, 1 = Top-Right, 2 = Bottom-Right, 3 = Bottom-Left
        positions = {
            0: (margin, page_height - margin - marker_size),           # Top-Left
            1: (page_width - margin - marker_size, page_height - margin - marker_size),  # Top-Right
            2: (page_width - margin - marker_size, margin),            # Bottom-Right
            3: (margin, margin),                                        # Bottom-Left
        }

        for marker_id, (x, y) in positions.items():
            marker_imgs[marker_id].seek(0)
            img_reader = ImageReader(marker_imgs[marker_id])
            c.drawImage(img_reader, x, y, width=marker_size, height=marker_size)

        c.save()
        overlay_buf.seek(0)

        # Merge overlay onto the original page
        overlay_reader = PdfReader(overlay_buf)
        overlay_page = overlay_reader.pages[0]
        page.merge_page(overlay_page)
        writer.add_page(page)

        print(f"  ✓ Page {page_num + 1}: {page_width:.0f}x{page_height:.0f} pts")

    with open(output_pdf_path, 'wb') as f:
        writer.write(f)

    print(f"✓ Saved marked PDF to {output_pdf_path}")
    return output_pdf_path


# Main execution
if __name__ == "__main__":
    import sys

    import argparse
    
    parser = argparse.ArgumentParser(
        description='Baby Log OMR - Optical Mark Recognition for handwritten baby tracking sheets.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
COMMANDS:
  generate
      Generate printable ArUco marker sheets (markers_sheet.png).
      Print and cut out the 4 corner markers, then tape them to the
      corners of your tracking sheet before photographing it.

  stamp <file.pdf>
      Add ArUco markers directly onto the corners of a PDF file.
      Outputs a new PDF named <file>_marked.pdf.
      Use this if you want to print a pre-marked sheet directly.

      Options:
        --marker-size   Size of each marker in PDF points (default: 60)
                        72 points = 1 inch. Larger = easier to detect.
        --pdf-margin    Distance from page edge in points (default: 20)

  <image.jpg/png>
      Process a photo of a filled-in tracking sheet.
      Detects the 4 ArUco corner markers, corrects perspective,
      then reads the handwritten X marks from the grid.

      Options:
        -t, --threshold   How dark a mark must be to count as detected.
                          Range: 0.0–1.0 (default: 0.15)
                          Lower = more sensitive (catches faint marks)
                          Higher = stricter (ignores smudges/noise)
                          Recommended range: 0.10–0.30

EXAMPLES:
  # Step 1: Generate corner markers to print and attach to your sheet
  python markers.py generate

  # Step 1 (alternative): Stamp markers directly onto a PDF template
  python markers.py stamp my_template.pdf
  python markers.py stamp my_template.pdf --marker-size 80 --pdf-margin 30

  # Step 2: After filling in the sheet, photograph it and process
  python markers.py photo.jpg
  python markers.py photo.jpg --threshold 0.20

OUTPUT FILES (after processing an image):
  baby_log_results.csv          Parsed entries (day, hour, pee, poo, small, big)
  baby_log_results_summary.txt  Human-readable summary
  baby_log_results_raw.csv      Raw per-cell detection scores
  debug_full.jpg                Full grid visualization with all detections
  corrected_perspective.jpg     Perspective-corrected image
  debug_exposure_corrected.jpg  Exposure-corrected image
  debug_markers_detected.jpg    Shows detected ArUco markers
        """
    )

    parser.add_argument('command', nargs='?', default=None,
                        help='Command or image path: "generate", "stamp <file.pdf>", or "<image.jpg>"')
    parser.add_argument('image', nargs='?', default=None,
                        help='Image or PDF path (used with "stamp" command)')
    parser.add_argument('-t', '--threshold', type=float, default=0.15,
                        metavar='FLOAT',
                        help='Mark detection threshold 0.0–1.0 (default: 0.15). '
                             'Lower = more sensitive, higher = stricter.')
    parser.add_argument('--marker-size', type=int, default=60,
                        metavar='POINTS',
                        help='Marker size in PDF points for "stamp" command (default: 60, 72pt = 1 inch)')
    parser.add_argument('--pdf-margin', type=int, default=20,
                        metavar='POINTS',
                        help='Margin from page edge in PDF points for "stamp" command (default: 20)')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == 'generate':
        size = 80
        print(f"Generating markers with size {size}x{size} pixels...")
        generate_markers(size=size, with_border=True)
        sys.exit(0)

    if args.command == 'stamp':
        if args.image is None:
            parser.error('"stamp" requires a PDF file path, e.g.: python markers.py stamp my_sheet.pdf')
        if not args.image.lower().endswith('.pdf'):
            parser.error(f'"{args.image}" does not look like a PDF file.')
        print("=" * 60)
        print("BABY LOG - Stamping ArUco markers onto PDF")
        print("=" * 60)
        print(f"Input PDF:   {args.image}")
        print(f"Marker size: {args.marker_size} pt  ({args.marker_size/72:.2f} inch)")
        print(f"Margin:      {args.pdf_margin} pt")
        add_markers_to_pdf(args.image, marker_size=args.marker_size, margin=args.pdf_margin)
        sys.exit(0)

    # If the bare argument is a PDF path, treat it as "stamp"
    if args.command.lower().endswith('.pdf'):
        print("=" * 60)
        print("BABY LOG - Stamping ArUco markers onto PDF")
        print("=" * 60)
        print(f"Input PDF:   {args.command}")
        print(f"Marker size: {args.marker_size} pt  ({args.marker_size/72:.2f} inch)")
        print(f"Margin:      {args.pdf_margin} pt")
        add_markers_to_pdf(args.command, marker_size=args.marker_size, margin=args.pdf_margin)
        sys.exit(0)

    if args.command == 'process':
        if args.image is None:
            parser.error('"process" requires an image path, e.g.: python markers.py process photo.jpg')
        image_path = args.image
    else:
        image_path = args.command
    
    mark_threshold = args.threshold

    print("=" * 60)
    print("BABY LOG OMR - Optical Mark Recognition")
    print("=" * 60)
    print(f"Mark detection threshold: {mark_threshold:.0%}")
    print("=" * 60)

    print(f"\n[1/7] Loading image: {image_path}")
    result = detect_and_correct_perspective(image_path, debug=True)

    marker_centers = None
    if result is None:
        print("\n❌ Failed to detect markers. Trying to process image directly...")
        corrected_img = cv2.imread(image_path)
        if corrected_img is None:
            print("❌ Could not load image")
            sys.exit(1)
        print("✓ Loaded image directly (no perspective correction)")
    else:
        corrected_img, marker_centers = result

    print("\n[2/7] Normalizing exposure...")
    if marker_centers is not None:
        corrected_img = normalize_exposure(corrected_img, marker_centers)
    else:
        print("  Skipping exposure correction (no marker centers available)")

    print("\n[3/7] Detecting grid lines...")
    h_lines, v_lines = detect_grid_lines(corrected_img)

    if len(h_lines) < 2 or len(v_lines) < 2:
        print("❌ Could not detect enough grid lines")
        sys.exit(1)

    print(f"  Grid: {len(h_lines)-1} rows × {len(v_lines)-1} columns")

    print("\n[4/7] Extracting cells...")
    cells = extract_cells(corrected_img, h_lines, v_lines)

    if not cells:
        print("❌ Could not extract cells from grid")
        sys.exit(1)

    print(f"\n[5/6] Analyzing cells for blue pen marks (threshold: {mark_threshold:.0%})...")
    results = map_cells_to_schedule(cells, mark_threshold=mark_threshold)

    print("\n[6/6] Saving results and creating debug visualization...")
    save_results(results, 'baby_log_results.csv')
    visualize_all_debug(corrected_img, h_lines, v_lines, cells, results, mark_threshold=mark_threshold)

    print("\n" + "=" * 60)
    print("✅ Processing complete!")
    print("=" * 60)
    print("\nOutput files:")
    print("  - baby_log_results.csv        (parsed entries)")
    print("  - baby_log_results_summary.txt (human-readable summary)")
    print("  - baby_log_results_raw.csv    (raw detection data)")
    print("  - debug_full.jpg              (comprehensive debug visualization)")
    print("  - corrected_perspective.jpg   (perspective-corrected image)")
    print("  - debug_exposure_corrected.jpg (exposure-corrected image)")
    print("  - debug_sample_region.jpg     (shows area used for exposure sampling)")

