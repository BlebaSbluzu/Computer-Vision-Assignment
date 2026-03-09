import cv2 as cv
import time
from functions import *

def run_inspection():

    for i in range(1,16):
        img = cv.imread('Orings/Oring' + str(i) + '.jpg', 0)
        before = time.time()
        thresh = otsu(img)
        bw = threshold(thresh, img.copy())
        bw = dialate(bw, 2)
        bw = erode(bw, 2)
        labeled_img = connected_components(bw)
        verdict, centroid_pos = analyze_oring(labeled_img)
        color = (0, 255, 0) if verdict == "PASS" else (0, 0, 255)
        rgb = cv.cvtColor(bw, cv.COLOR_GRAY2RGB)
        after = time.time()
        fin = after-before
        print("Time taken to process: " + str(after-before))
        cv.putText(rgb, f"Status: {verdict}", (20, 30), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv.putText(rgb, f"Time: {fin:.3f}", (20,50), cv.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)
        cv.imshow("Thresholded Image", rgb)
        cv.waitKey(0)
    cv.destroyAllWindows()

if __name__ == "__main__":
    run_inspection()