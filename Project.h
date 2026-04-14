#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <fstream>
#include <filesystem>

class CProject {
public:
    // 5. 성능 지표용 변수
    int m_nTP = 0; // True Positive
    int m_nFN = 0; // False Negative
    int m_nFP = 0; // False Positive
    std::string m_ProcessingFileName; // 현재 이미지 경로 저장용

    // 메인 함수
    void Run3(cv::Mat Input, cv::Mat& Output, std::string strFrame, bool bFirstRun, bool bVerbose);

private:
    // IoU 계산 함수 (5번 항목)
    double GetIoU(cv::Rect a, cv::Rect b);
};