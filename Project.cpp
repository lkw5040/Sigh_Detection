#include "Project.h"
#include <iostream>
#include <vector>

// [도움 함수] IoU(Intersection over Union) 계산
// 검출된 박스와 정답 박스가 얼마나 겹치는지 0~1 사이 값으로 반환
double CProject::GetIoU(cv::Rect a, cv::Rect b) {
    int interArea = (a & b).area();              // 교집합 면적
    int unionArea = a.area() + b.area() - interArea; // 합집합 면적
    if (unionArea <= 0) return 0.0;
    return (double)interArea / unionArea;
}

void CProject::Run3(cv::Mat Input, cv::Mat& Output, std::string strFrame, bool bFirstRun, bool bVerbose) {
    // 1. 처음 실행 시 성능 지표 초기화
    if (bFirstRun) {
        m_nTP = m_nFN = m_nFP = 0;
    }

    // 2. GT(Ground Truth) 데이터 읽어오기
    std::vector<cv::Rect> rtGtBbox;
    std::filesystem::path imgPath(m_ProcessingFileName);
    std::stringstream ss;
    // 경로 설정: 현재 이미지 경로를 기준으로 ../training/labels/ 폴더 내의 txt 파일을 찾음
    ss << imgPath.parent_path().parent_path().string() << "/training/labels/" << imgPath.stem().string() << ".txt";

    std::ifstream ifs(ss.str());
    std::string line;
    while (std::getline(ifs, line)) {
        std::stringstream ss_line(line);
        int cls; double cx, cy, w, h;
        if (!(ss_line >> cls >> cx >> cy >> w >> h)) continue;

        if (cls == 1) { // dataset.yaml에서 확인한 speedlimit 번호 (보통 1)
            // YOLO의 상대 좌표를 이미지 픽셀 좌표로 변환
            cv::Rect box(
                (cx - w / 2.0) * Input.cols,
                (cy - h / 2.0) * Input.rows,
                w * Input.cols,
                h * Input.rows
            );
            rtGtBbox.push_back(box);
            // 정답 박스 시각화 (분홍색)
            cv::rectangle(Input, box, cv::Scalar(255, 0, 255), 2);
        }
    }

    // 3. 속도 제한 표지판 검출 (적색 판별 및 이진화)
    cv::Mat red_mask;

    /* [방법 1] HSV 색 공간 이용 (성능 향상용 추천 방식) */
    /*
    cv::Mat hsv, mask1, mask2;
    cv::cvtColor(Input, hsv, cv::COLOR_BGR2HSV);
    // 빨간색의 두 범위를 합쳐서 추출
    cv::inRange(hsv, cv::Scalar(0, 120, 70), cv::Scalar(10, 255, 255), mask1);
    cv::inRange(hsv, cv::Scalar(170, 120, 70), cv::Scalar(180, 255, 255), mask2);
    red_mask = mask1 | mask2;
    */

    /* [방법 2] 단순 RGB 채널 연산 (직관적인 방식) */
    
    std::vector<cv::Mat> channels;
    cv::split(Input, channels); // 0:Blue, 1:Green, 2:Red
    // Red 성분이 Green/Blue의 평균보다 압도적으로 높은 영역 계산
    cv::Mat red_diff = channels[2] - (channels[1] / 2 + channels[0] / 2);
    cv::threshold(red_diff, red_mask, 50, 255, cv::THRESH_BINARY);
    

    // [Step 2] 노이즈 제거 및 구멍 메우기 (모폴로지)
    cv::morphologyEx(red_mask, red_mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));

    /*
    // [Step 3] 연결 영역 라벨화 및 판단<기존>
    cv::Mat labels, stats, centroids;
    int nLabels = cv::connectedComponentsWithStats(red_mask, labels, stats, centroids);

    std::vector<cv::Rect> rtDetBbox;
    for (int i = 1; i < nLabels; i++) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        double ratio = (double)w / h;

        // 판단 기준: 면적이 500픽셀 이상이고, 가로세로 비율이 1:1에 가까운지 확인
        if (area > 500 && ratio > 0.8 && ratio < 1.2) {
            cv::Rect detBox(stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP), w, h);
            rtDetBbox.push_back(detBox);
            // 검출 박스 시각화 (초록색)
            cv::rectangle(Input, detBox, cv::Scalar(0, 255, 0), 2);
        }
    }
    */

    
    // [Step 3] 연결 영역 라벨화 및 '내부 색상 구성' 정밀 판단 <기원 흰색 + 검은색 2번째 도약본>
    cv::Mat labels, stats, centroids;
    int nLabels = cv::connectedComponentsWithStats(red_mask, labels, stats, centroids);

    std::vector<cv::Rect> rtDetBbox;
    for (int i = 1; i < nLabels; i++) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        int x = stats.at<int>(i, cv::CC_STAT_LEFT);
        int y = stats.at<int>(i, cv::CC_STAT_TOP);
        int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        double ratio = (double)w / h;

        // 1차 필터: 기본적인 크기와 동그란 모양 확인
        if (area > 500 && ratio > 0.8 && ratio < 1.2) {
        
            // 2차 필터 시작: 내부 색상 분석 (ROI)
            cv::Rect roiRect(x, y, w, h);
            roiRect &= cv::Rect(0, 0, Input.cols, Input.rows); 
            cv::Mat roi = Input(roiRect);
            
            cv::Mat roiHsv;
            cv::cvtColor(roi, roiHsv, cv::COLOR_BGR2HSV);
            
            // --- [흰색(White) 추출] ---
            cv::Mat whiteMask;
            // 채도가 낮고 명도가 높은 영역
            cv::inRange(roiHsv, cv::Scalar(0, 0, 150), cv::Scalar(180, 60, 255), whiteMask);
            double whiteRatio = (double)cv::countNonZero(whiteMask) / (roi.cols * roi.rows);
    
            // --- [검은색(Black) 추출] ---
            cv::Mat blackMask;
            // 색상/채도 무관, 명도가 아주 낮은 영역 (0 ~ 70)
            cv::inRange(roiHsv, cv::Scalar(0, 0, 0), cv::Scalar(180, 255, 70), blackMask);
            double blackRatio = (double)cv::countNonZero(blackMask) / (roi.cols * roi.rows);
    
            // --- [최종 승인] ---
            // 근거: 흰색은 10% 이상, 검은색(숫자)은 2% 이상 존재해야 함
            if (whiteRatio > 0.20 && blackRatio > 0.0) { 
                cv::Rect detBox(x, y, w, h);
                rtDetBbox.push_back(detBox);
                cv::rectangle(Input, detBox, cv::Scalar(0, 255, 0), 2); // 초록색 박스 (최종 통과)
            
                // 디버깅: 화면에 비율 표시 (필요 시 주석 해제)
            
                std::string label = "W:" + std::to_string(int(whiteRatio*100)) + "% B:" + std::to_string(int(blackRatio*100)) + "%";
                cv::putText(Input, label, cv::Point(x, y - 10), 1, 0.8, cv::Scalar(255, 255, 0), 1);
            }
        }
    }
    

/*
    // [Step 3] 연결 영역 라벨화 및 '내부 흰색 비율' 판단<기원 수정>
    cv::Mat labels, stats, centroids;
    int nLabels = cv::connectedComponentsWithStats(red_mask, labels, stats, centroids);
    std::vector<cv::Rect> rtDetBbox;
    for (int i = 1; i < nLabels; i++) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        int x = stats.at<int>(i, cv::CC_STAT_LEFT);
        int y = stats.at<int>(i, cv::CC_STAT_TOP);
        int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        double ratio = (double)w / h;

        // 1차 필터: 면적과 가로세로 비율 확인
        if (area > 500 && ratio > 0.8 && ratio < 1.2) {

            // --- [추가 로직] 내부 흰색 비중 검사 ---

            // 1. 후보 영역(ROI) 잘라내기
            cv::Rect roiRect(x, y, w, h);
            // 이미지 경계 밖으로 나가지 않도록 안전장치
            roiRect &= cv::Rect(0, 0, Input.cols, Input.rows);
            cv::Mat roi = Input(roiRect);

            // 2. ROI 내에서 흰색 영역 추출 (HSV 기준)
            cv::Mat roiHsv, whiteMask;
            cv::cvtColor(roi, roiHsv, cv::COLOR_BGR2HSV);

            // 흰색의 범위: 색상(H)은 무관, 채도(S)는 낮고, 명도(V)는 높아야 함
            // S: 0~50 (색이 거의 없음), V: 150~255 (밝음)
            cv::inRange(roiHsv, cv::Scalar(0, 0, 150), cv::Scalar(180, 50, 255), whiteMask);

            // 3. 흰색 픽셀 비율 계산
            double whitePixels = cv::countNonZero(whiteMask);
            double totalPixels = roi.cols * roi.rows;
            double whiteRatio = whitePixels / totalPixels;

            // 4. 최종 판단: 빨간 테두리 안에 흰색이 10% 이상 있는가?
            if (whiteRatio > 0.20) {
                cv::Rect detBox(x, y, w, h);
                rtDetBbox.push_back(detBox);
                cv::rectangle(Input, detBox, cv::Scalar(0, 255, 0), 2); // 진짜 표지판으로 인정!

                // (선택 사항) 디버깅용: 흰색 비율 출력
                cv::putText(Input, std::to_string(whiteRatio).substr(0,4), cv::Point(x, y-5), 1, 1, cv::Scalar(0,255,0));
            }
        }
    }
    */


    // 4. 성능 평가 (TP, FP, FN 판단)
    double iouThreshold = 0.5; // 임계치 (0.5 또는 0.75)
    std::vector<bool> detMatched(rtDetBbox.size(), false);

    for (const auto& gt : rtGtBbox) {
        bool found = false;
        for (size_t i = 0; i < rtDetBbox.size(); i++) {
            if (!detMatched[i] && GetIoU(gt, rtDetBbox[i]) >= iouThreshold) {
                m_nTP++;           // 진짜 정답을 찾음
                detMatched[i] = true;
                found = true;
                break;
            }
        }
        if (!found) m_nFN++;       // 정답을 놓침
    }
    for (bool matched : detMatched) {
        if (!matched) m_nFP++;     // 정답이 아닌데 검출함
    }

    // 5. 실시간 지표 계산 (Verbose 모드일 때 출력)
    if (bVerbose) {
        double precision = (m_nTP + m_nFP > 0) ? (double)m_nTP / (m_nTP + m_nFP) : 0;
        double recall = (m_nTP + m_nFN > 0) ? (double)m_nTP / (m_nTP + m_nFN) : 0;
        double f1 = (precision + recall > 0) ? 2 * (precision * recall) / (precision + recall) : 0;

        std::string info = "TP:" + std::to_string(m_nTP) + " FN:" + std::to_string(m_nFN) + " FP:" + std::to_string(m_nFP);
        cv::putText(Input, info, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);
    }

    Output = Input; // 최종 이미지 반환
}
