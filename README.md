# Facial Recognition slideshow (Ruby on Rails)

## Run it (Mac)
    cd face_slides
    bundle install
    bin/rails server
Open http://localhost:3000 (use localhost so the camera works).

## Controls
- Next/back: arrow keys, space, click the slide, swipe, or the on-screen arrows
- f fullscreen, l toggle the face lab, m music on/off (starts off)
- The face lab opens by itself on the "4 stages", "Haar cascades" and "Verification vs. identification" slides

## Notes
- Needs internet at runtime for fonts, MediaPipe and OpenCV.js (Haar cascades). The lab loads them the first time it runs.
- Matching in the lab is a teaching demo built from MediaPipe landmark distances, not a production recognizer.
- Slides live in app/views/slides/index.html.erb. Each <section class="slide"> has data-t (zoom, slide, wipe, rise, flip, blur) to pick its transition.
